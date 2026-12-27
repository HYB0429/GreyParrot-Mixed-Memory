# -*- coding: utf-8 -*-
"""对拍：按官方 model.py 的 sparse-attention 语义（gather topk_idxs + attn_sink）写一个参考前向，
   和 csa2_v100 的 dense-mask 前向比数值（同权重、同输入、fp32）。"""
import torch, torch.nn.functional as F
import csa2_v100 as C

torch.manual_seed(0)
cfg = C.CSA2Config(vocab=1024, d=256, n_heads=4, head_dim=64, rope_head_dim=16, q_lora=64, o_groups=4, o_lora=32,
                   window=16, compress_ratio=2, index_n_heads=4, index_head_dim=32, index_topk=8, ff=512, swiglu_limit=10.0)
m = C.GreyCSA2(cfg).cuda().eval()
L = m.layers[2]            # 第一个 full 层 (layers 0,1 是 swa; layer2 = full)
assert L.mode == "full"
B, T = 2, 64
x = torch.randn(B, T, cfg.d, device="cuda") * 1.0
freqs = m.freqs_swa; freqs_c = m.freqs_comp
nc = T // cfg.compress_ratio
H, hd, rd = cfg.n_heads, cfg.head_dim, cfg.rope_head_dim

with torch.no_grad():
    # ---- dense 版（我的实现）----
    shared = {}
    out_dense, aux = L(x.clone(), freqs, freqs_c, shared, cfg)

    # ---- 官方语义参考版（gather topk_idxs + sink）----
    qr = L.q_norm(L.wq_a(x))
    q = C.rope_full(L.wq_b(qr).float().view(B, T, H, hd), freqs[:T])
    kvw = C.rope_full(L.kv_norm(L.wkv(x).float()), freqs[:T])
    latent = L.compressor(x)
    fcomp = freqs_c[::cfg.compress_ratio][:nc]
    score, _ = L.indexer(x, qr, latent, freqs[:T], fcomp)
    clen = (torch.arange(1, T + 1, device="cuda") // cfg.compress_ratio).unsqueeze(0)
    score = score.masked_fill(torch.arange(nc, device="cuda").view(1, 1, nc) >= clen.unsqueeze(-1), float("-inf"))
    k = min(cfg.index_topk, nc)
    idxs = score.topk(k, dim=-1).indices.sort(dim=-1).values      # (B,T,k) 位置序（官方 sort）
    kv_comp = C.rope_full(latent, fcomp)
    kv_all = torch.cat([kvw, kv_comp], dim=1)                     # (B, T+nc, hd)
    # window idxs (官方 get_window_topk_idxs, start_pos=0)
    W = cfg.window
    end = torch.arange(T, device="cuda").unsqueeze(1)
    widx = (end - W + 1).clamp(0) + torch.arange(min(T, W), device="cuda")
    widx = torch.where(widx > end, torch.full_like(widx, -1), widx)     # (T, win)
    widx = widx.unsqueeze(0).expand(B, -1, -1)
    # 官方：compress idxs 加上 offset = window 部分长度 (= T)，-1 保持 -1（不可见→-1）
    cidx = torch.where(idxs >= clen.unsqueeze(-1), torch.full_like(idxs, -1), idxs + T)
    topk_idxs = torch.cat([widx, cidx], dim=-1).int()
    # sparse attention（按官方 kernel：gather + 掩码 + sink 进分母）
    scale = hd ** -0.5
    out_ref = torch.empty(B, T, H, hd, device="cuda")
    for b in range(B):
        for t in range(T):
            ids = topk_idxs[b, t]                                  # (win+k,)
            valid = ids >= 0
            g = kv_all[b, ids.clamp_min(0)]                        # (K, hd)
            s = (q[b, t].float() @ g.float().T) * scale            # (H, K)
            s = s.masked_fill(~valid.unsqueeze(0), float("-inf"))
            m_ = s.max(dim=-1, keepdim=True).values
            e = torch.exp(s - m_)
            denom = e.sum(-1, keepdim=True) + torch.exp(L.attn_sink.view(H, 1) - m_)
            p = e / denom
            out_ref[b, t] = p @ g.float()
    out_ref = C.rope_full(out_ref, freqs[:T], inverse=True)
    G = cfg.o_groups
    og = torch.einsum("btgi,gri->btgr", out_ref.reshape(B, T, G, -1), L.wo_a.float())
    out_ref = L.wo_b(og.reshape(B, T, -1))

    d_out = (out_dense - out_ref).abs().max().item()
    print(f"[ref] dense vs official-style gather: maxdiff={d_out:.3e}  (out_absmax={out_ref.abs().max():.3f})")
    # 以及 aux(KL) 是否有限
    print("[ref] aux:", float(aux))
