# -*- coding: utf-8 -*-
"""Qwen3.5-0.8B 部分层注意力替换：只把几层的 token mixer 换成 RKMv2 / PAA 查表 KV.

复用原 Qwen3_5TextModel 的 forward（mrope / causal mask 等都由原模型处理），
只把选中的 layer 对象替换成 ReplacedLayer（同样的调用签名，内部换 mixer），
其它层保持预训练原样。

spec: dict 或 "22:rkm,23:paa" 字符串，值为 "rkm" 或 "paa"。
"""
from __future__ import annotations

import os

import torch
from torch import nn

from .paa import PAALookupFusion, PAATableConfig
from .rkm import RKMv2, RKMConfig
from .csa2_lite import CSA2Lite, CSA2Config
from .paa_shared import SharedPAAProducer, SharedPAAReader
from .paa_pq import AttnEngramPQ, PAAPQConfig

QWEN_PATH = os.environ.get("GREYQWEN_BASE", "Qwen/Qwen3.5-0.8B-Base")

RKM_KW = dict(d_model=1024, n_heads=8, modes=4, rank=16, chunk=128,
              use_rope=True, use_phase=True, value_rank=16,
              reg_orth=1.0, mode_band=1.0, use_qk_temp=True)
PAA_KW = dict(d_model=1024, n_heads=8, window=64, basis_slots=64, top_k=2,
              groups=4, fallback_threshold=0.5, recon_weight=1.0,
              internal_norm=True, use_rel_pos=True)
# AttnEngram-PQ：head_dim=128，8 子空间 × 256 码（子维 16），每 token·head 19 B
PAA_PQ_KW = dict(d_model=1024, n_heads=8, window=64, pq_subspaces=8, pq_codes=256,
                 pq_stages=1, fallback_threshold=0.5, recon_weight=1.0,
                 internal_norm=True, use_rel_pos=True)

# Qwen3.5-0.8B: 3,7,11,15,19,23 为 full_attention；其余 18 层 linear_attention
FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23]
LINEAR_LAYERS = [i for i in range(24) if i not in FULL_ATTN_LAYERS]

SPECS = {
    "paa2s": {19: "paa_prod", 23: "paa_read"},              # 2 层共享 1 张 PAA 表
    "paa3s": {15: "paa_prod", 19: "paa_read", 23: "paa_read"},   # 3 层共享 1 张 PAA 表（同 paa3 的层）
    "paa3s2": {15: "paa_prod", 19: "paa_prod", 23: "paa_read"},  # 3 层 2 张表（15 自用；19 产；23 读 19）
    "paa6s": {3: "paa_prod", 7: "paa_read", 11: "paa_read", 15: "paa_read", 19: "paa_read", 23: "paa_read"},  # 6 层共享 1 张表
    "rkm6": {i: "rkm" for i in LINEAR_LAYERS[-6:]},     # 最后 6 个 GDN 层 → RKMv2
    "rkm12": {i: "rkm" for i in LINEAR_LAYERS[-12:]},   # 最后 12 个 GDN 层 → RKMv2
    "rkm18": {i: "rkm" for i in LINEAR_LAYERS},         # 全部 18 个 GDN 层 → RKMv2
    "rkmpaa": {21: "rkm", 22: "rkm", 23: "paa"},            # RKM2 + PAA1（最后 3 层：2 个 linear→RKMv2 + 1 个 full→PAA）
    "csa2_3": {21: "csa2", 22: "csa2", 23: "csa2"},         # CSA2 对照：同 rkmpaa 的 3 层
    "csa2_paa3": {15: "csa2", 19: "csa2", 23: "csa2"},      # CSA2 对照：同 paa3 的 3 层
    "csa2_1": {23: "csa2"},                                 # CSA2 对照：同 paa1 的 1 层
    "paa1": {23: "paa"},                                    # 只换最后一层 full_attention
    "paa2": {19: "paa", 23: "paa"},                         # 换最后 2 个 full_attention
    "paa3": {15: "paa", 19: "paa", 23: "paa"},              # 换掉 3 个 full_attention
    "paa6": {i: "paa" for i in FULL_ATTN_LAYERS},            # 换掉全部 6 个 full_attention
    "rkm3": {20: "rkm", 21: "rkm", 22: "rkm"},               # 换掉最后 3 个 linear_attention
    "mix4": {20: "rkm", 21: "rkm", 22: "rkm", 23: "paa"},    # 最后 4 层：RKMv2×3 + PAA×1
    "paa1pq": {23: "paapq"},                                 # AttnEngram-PQ：只换最后一层
    "paa3pq": {15: "paapq", 19: "paapq", 23: "paapq"},       # AttnEngram-PQ：3 层
    "rkmpq": {21: "rkm", 22: "rkm", 23: "paapq"},            # RKMv2×2 + AttnEngram-PQ
}


def parse_spec(spec):
    if isinstance(spec, str) and spec in SPECS:
        return dict(SPECS[spec])
    if isinstance(spec, dict):
        spec = dict(spec)
        if all(isinstance(k, int) for k in spec):
            return spec
    out = {}
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            continue
        i, k = tok.split(":")
        out[int(i)] = k.strip()
    return out


def _init_small(m):
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
    # zero-init output projection: replaced layer starts as residual-identity
    if hasattr(m, "out") and isinstance(m.out, nn.Linear):
        nn.init.zeros_(m.out.weight)
        if m.out.bias is not None:
            nn.init.zeros_(m.out.bias)


class ReplacedLayer(nn.Module):
    """与 Qwen3_5DecoderLayer 相同调用签名；token mixer 换成 RKMv2 / PAALookupFusion。"""

    def __init__(self, kind, old_layer, mixer):
        super().__init__()
        self.kind = kind
        self.block_type = old_layer.block_type
        self.input_layernorm = old_layer.input_layernorm
        self.post_attention_layernorm = old_layer.post_attention_layernorm
        self.mlp = old_layer.mlp
        self.mixer = mixer
        self.last_aux = None

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                position_ids=None, cache=None, **kwargs):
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
        self.lm = src.model.language_model
        self.lm_head = src.lm_head
        self.spec = parse_spec(spec)
        for i, kind in sorted(self.spec.items()):
            old = self.lm.layers[i]
            if kind == "rkm":
                mixer = RKMv2(RKMConfig(**dict(rkm_kw or RKM_KW)))
                ok = old.block_type == "linear_attention"
            elif kind == "paa":
                mixer = PAALookupFusion(PAATableConfig(**dict(paa_kw or PAA_KW)))
                ok = old.block_type == "full_attention"
            elif kind == "paapq":
                mixer = AttnEngramPQ(PAAPQConfig(**dict(paa_pq_kw or PAA_PQ_KW)))
                ok = old.block_type == "full_attention"
            elif kind == "csa2":
                mixer = CSA2Lite(CSA2Config())
                ok = old.block_type == "full_attention"
            elif kind in ("paa_prod", "paa_read"):
                cfg_p = PAATableConfig(**dict(paa_kw or PAA_KW))
                mixer = SharedPAAProducer(cfg_p) if kind == "paa_prod" else SharedPAAReader(cfg_p)
                ok = old.block_type == "full_attention"
            else:
                raise ValueError(kind)
            if not ok:
                print(f"[warn] layer {i} block_type={old.block_type} replaced by {kind}",
                      flush=True)
            _init_small(mixer)
            self.lm.layers[i] = ReplacedLayer(kind, old, mixer).to(dtype)
        self.replaced_idx = sorted(self.spec)
        # 把 reader 绑定到它前面最近的 producer（共享同一份 KV 表）
        prods = [i for i, k in sorted(self.spec.items()) if k == "paa_prod"]
        for i, k in sorted(self.spec.items()):
            if k == "paa_read":
                cand = [q for q in prods if q < i]
                if not cand:
                    raise ValueError(f"paa_read layer {i} has no preceding paa_prod")
                self.lm.layers[i].mixer.producers.append(self.lm.layers[max(cand)].mixer)
        self.lm_head.weight = self.lm.embed_tokens.weight  # tied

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


def load_partial(spec, path=QWEN_PATH, dtype=torch.bfloat16):
    from transformers import Qwen3_5ForConditionalGeneration
    src = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa")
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
    """运行态字节（B=1）：未替换层按原模型（GDN fp32 状态 + GQA KV bf16），
    替换层按 RKMv2 状态 / PAA 查表码 + 窗口。"""
    spec = parse_spec(spec) if not isinstance(spec, dict) else dict(spec)
    n_full_orig = sum(1 for i in FULL_ATTN_LAYERS
                      if spec.get(i) not in ("paa", "paa_prod", "paa_read", "paapq", "csa2"))
    n_paa = sum(1 for i in range(24) if spec.get(i) in ("paa", "paa_prod"))
    n_paapq = sum(1 for i in range(24) if spec.get(i) == "paapq")
    n_csa2 = sum(1 for i in range(24) if spec.get(i) == "csa2")          # 可在任意层
    n_lin_orig = sum(1 for i in LINEAR_LAYERS if spec.get(i) not in ("rkm", "csa2"))
    n_rkm = sum(1 for i in LINEAR_LAYERS if spec.get(i) == "rkm")
    gdn = n_lin_orig * (262144 + 18432) * 4        # fp32 recurrent + conv state
    kv = n_full_orig * T * 2 * 2 * 256 * 2          # bf16 KV: 2(k,v)*2(kv_heads)*256*2B
    rkm = n_rkm * (B * 4 * 8 * 16 * 16 * 4)         # fp32 状态
    H, W, dh = 8, PAA_KW["window"], PAA_KW["d_model"] // PAA_KW["n_heads"]
    codes = n_paa * max(0, T - W) * H * (25 + 2)
    win = n_paa * (2 * H * (W - 1) * dh * 4 + 2 * H * dh * 4)
    pq_per_head = 2 * PAA_PQ_KW["pq_stages"] * PAA_PQ_KW["pq_subspaces"] + 3
    codes += n_paapq * max(0, T - W) * H * pq_per_head
    win += n_paapq * (2 * H * (W - 1) * dh * 4 + 2 * H * dh * 4)
    # CSA2-lite（bf16 记账）：窗口 KV + 压缩组 KV (G=T//4) + index keys
    G = T // 4
    csa2_win = n_csa2 * W * 2 * H * dh * 2
    csa2_comp = n_csa2 * G * 2 * H * dh * 2 + n_csa2 * G * 32 * 2
    total = gdn + kv + rkm + codes + win + csa2_win + csa2_comp
    return dict(gdn=gdn, kv=kv, rkm=rkm, paa_codes=codes, paa_window=win,
                csa2_window=csa2_win, csa2_comp=csa2_comp,
                total=total, n_paa=n_paa, n_paapq=n_paapq, n_rkm=n_rkm, n_csa2=n_csa2)


if __name__ == "__main__":
    m = load_partial("paa3")
    print(count_params(m))
    ids = torch.randint(0, 1000, (1, 16))
    m = m.cuda()
    ids = ids.cuda()
    h, aux = m(ids)
    print("h", tuple(h.shape), "aux", [float(a) for a in aux])
    for T in (4096, 16384):
        print("T", T, "paa3", state_bytes_analytic("paa3", T), "base", state_bytes_analytic({}, T))
