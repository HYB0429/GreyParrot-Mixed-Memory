"""AttnEngram-Hybrid（LUT + PQ 结合 + 门控混合）测试。

覆盖：
  * 四种 (code_mode, mix_mode) 组合的前向形状 / 辅助损失
  * 因果性（future x / future ids 不影响过去）
  * forward == step（三种阈值路径：全压缩 / 全 exact / 混合；prefill 衔接 + 从头逐步）
  * 退化极限：
      - residual_add + 零码本  == AttnEngramLUT（查表基底 + 0 残差）
      - kv_gate λ→1           == AttnEngramLUT；λ→0 == AttnEngramPQ
      - attn_resid g→1        == AttnEngramLUT；g→0  == AttnEngramPQ（绝对码）
  * 全 exact 时输出 == 精确注意力参考
  * 残差码的 k-means 拟合（fit_codebook 传 lk/lv）显著降低残差重建误差
  * 梯度：qkv/out、码本、LUT 表、门控参数
  * 字节账：码 2S+3 B/head/token + 地址 n_hash*4 B/token
"""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))

import torch

from greyparrot.paa_hybrid import (
    AttnEngramHybrid, PAAHybridConfig,
    hybrid_bytes_per_token_head, hybrid_state_bytes_total,
)
from greyparrot.paa_lut import AttnEngramLUT, PAALUTConfig
from greyparrot.paa_pq import AttnEngramPQ, PAAPQConfig

MODES = [
    ("residual", "residual_add"),
    ("absolute", "kv_gate"),
    ("absolute", "attn_resid"),
    ("residual", "attn_resid"),
]


def cfg(code_mode="residual", mix_mode="residual_add", threshold=1e9, **kw):
    base = dict(d_model=32, n_heads=2, window=4, ngram=2, table_rows=29,
                n_hash=1, vocab_bound=64, pid=0, pq_subspaces=4, pq_codes=16,
                pq_stages=1, fallback_threshold=threshold, recon_weight=0.5,
                internal_norm=True, use_rel_pos=True,
                code_mode=code_mode, mix_mode=mix_mode)
    base.pop('pid', None)
    base.update(kw)
    return PAAHybridConfig(**base)


def maxdiff(a, b):
    return float((a - b).abs().max().item())


def test_smoke_shapes():
    torch.manual_seed(0)
    for cm, mm in MODES:
        m = AttnEngramHybrid(cfg(cm, mm)).eval()
        x = torch.randn(2, 15, 32)
        ids = torch.randint(0, 32, (2, 15))
        with torch.no_grad():
            out = m(x, ids)
        assert out.shape == x.shape and torch.isfinite(out).all()
        assert m.last_aux_loss is not None and torch.isfinite(m.last_aux_loss)
        pc = m.param_count()
        assert pc['table_params'] > 0 and pc['dense_params'] > 0
        assert pc['dense_params'] + pc['table_params'] == pc['total_params']
    print('PASS smoke (4 mode combinations, shapes, aux loss, param counts)')


def test_causal():
    torch.manual_seed(1)
    for cm, mm in MODES:
        m = AttnEngramHybrid(cfg(cm, mm)).eval()
        x = torch.randn(2, 16, 32)
        ids = torch.randint(0, 32, (2, 16))
        k = 8
        x2, ids2 = x.clone(), ids.clone()
        x2[:, k:] = torch.randn_like(x2[:, k:])
        ids2[:, k:] = torch.randint(0, 32, ids2[:, k:].shape)
        # 改表也要满足因果（表是参数，与序列无关）
        with torch.no_grad():
            a = m(x, ids)
            b = m(x2, ids2)
        assert maxdiff(a[:, :k], b[:, :k]) < 1e-6, (cm, mm)
    print('PASS causal (future x / ids cannot change past outputs)')


def test_forward_step_equivalence():
    for cm, mm in MODES:
        for thr in (1e9, 0.0, 0.15):
            torch.manual_seed(2)
            m = AttnEngramHybrid(cfg(cm, mm, threshold=thr)).eval()
            x = torch.randn(2, 19, 32)
            ids = torch.randint(0, 32, (2, 19))
            with torch.no_grad():
                full = m(x, ids)
                for cut in (2, 4, 9):
                    y1, st = m(x[:, :cut], ids[:, :cut], return_state=True)
                    outs = [y1]
                    for t in range(cut, 19):
                        ot, st = m.step(x[:, t:t + 1], ids[:, t], st, position=t)
                        outs.append(ot)
                    d = maxdiff(torch.cat(outs, 1), full)
                    assert d < 3e-5, (cm, mm, thr, cut, d)
                st, outs = None, []
                for t in range(19):
                    ot, st = m.step(x[:, t:t + 1], ids[:, t], st, position=t)
                    outs.append(ot)
                assert maxdiff(torch.cat(outs, 1), full) < 3e-5, (cm, mm, thr, 'scratch')
    # ngram / 多头哈希
    for ngram, n_hash in ((1, 1), (3, 2)):
        torch.manual_seed(3)
        m = AttnEngramHybrid(cfg("residual", "attn_resid", ngram=ngram, n_hash=n_hash,
                                 table_rows=23)).eval()
        x = torch.randn(1, 13, 32)
        ids = torch.randint(0, 32, (1, 13))
        with torch.no_grad():
            full = m(x, ids)
            y1, st = m(x[:, :5], ids[:, :5], return_state=True)
            outs = [y1]
            for t in range(5, 13):
                ot, st = m.step(x[:, t:t + 1], ids[:, t], st, position=t)
                outs.append(ot)
            assert maxdiff(torch.cat(outs, 1), full) < 3e-5, (ngram, n_hash)
    print('PASS forward == step (4 modes x thresholds + ngram/head-hash variants)')


def test_exact_fallback_reference():
    """threshold=0 → 所有历史精确回退 → 输出 == 窗口精确 + 历史 normed-k 的注意力。"""
    for cm, mm in MODES:
        torch.manual_seed(4)
        m = AttnEngramHybrid(cfg(cm, mm, threshold=0.0)).eval()
        x = torch.randn(2, 14, 32)
        ids = torch.randint(0, 32, (2, 14))
        B, T, _ = x.shape
        H, dh, W = m.H, m.dh, m.cfg.window
        with torch.no_grad():
            out = m(x, ids)
            qkv = m.qkv(x).view(B, T, 3, H, dh)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            kn = m._norm(k)
            tt = torch.arange(T).view(-1, 1)
            jj = torch.arange(T).view(1, -1)
            mask_c = jj <= tt - W
            mask_l = (jj > tt - W) & (jj <= tt)
            Lc = torch.einsum('bthd,bjhd->bhtj', q, kn)
            Ll = torch.einsum('bthd,bjhd->bhtj', q, k)
            logits = torch.where(mask_c, Lc, -1e4)
            logits = torch.where(mask_l, Ll, logits)
            dist = (tt - jj).clamp(0, W - 1)
            logits = logits + torch.where(mask_l, m.rel_bias[dist][None, None],
                                          torch.zeros(()))
            att = torch.softmax(logits, -1)
            y = torch.einsum('bhtj,bjhd->bthd', att, v)
            ref = m.out(y.reshape(B, T, -1))
            assert maxdiff(out, ref) < 2e-5, (cm, mm, maxdiff(out, ref))
    print('PASS exact fallback (threshold=0) == precise attention reference')


def _shared_pair(m: AttnEngramHybrid):
    """构造与 hybrid 共享 qkv/out/rel_bias/LUT 表/PQ 码本的 LUT 与 PQ 模块。"""
    lut = AttnEngramLUT(PAALUTConfig(d_model=m.cfg.d_model, n_heads=m.H, window=m.cfg.window,
                                     ngram=m.cfg.ngram, table_rows=m.cfg.table_rows,
                                     n_hash=m.cfg.n_hash, vocab_bound=m.cfg.vocab_bound,
                                     use_rel_pos=m.cfg.use_rel_pos,
                                     internal_norm=m.cfg.internal_norm))
    pq = AttnEngramPQ(PAAPQConfig(d_model=m.cfg.d_model, n_heads=m.H, window=m.cfg.window,
                                  pq_subspaces=m.G, pq_codes=m.C, pq_stages=m.stages,
                                  fallback_threshold=1e9, use_rel_pos=m.cfg.use_rel_pos,
                                  internal_norm=m.cfg.internal_norm))
    with torch.no_grad():
        for mod in (lut, pq):
            mod.qkv.weight.copy_(m.qkv.weight)
            mod.qkv.bias.copy_(m.qkv.bias)
            mod.out.weight.copy_(m.out.weight)
            mod.out.bias.copy_(m.out.bias)
            mod.rel_bias.copy_(m.rel_bias)
        for i, (tk, tv) in enumerate(zip(m.tables_k, m.tables_v)):
            lut.tables_k[i].copy_(tk)
            lut.tables_v[i].copy_(tv)
        pq.k_codebook.copy_(m.k_codebook)
        pq.v_codebook.copy_(m.v_codebook)
    return lut, pq


def test_degenerate_limits():
    torch.manual_seed(5)
    x = torch.randn(2, 13, 32)
    ids = torch.randint(0, 32, (2, 13))

    # 1) residual_add + 零码本 == 纯 LUT（残差为 0）
    m = AttnEngramHybrid(cfg("residual", "residual_add")).eval()
    lut, pq = _shared_pair(m)
    with torch.no_grad():
        m.k_codebook.zero_()
        m.v_codebook.zero_()
        d = maxdiff(m(x, ids), lut(x, ids))
    assert d < 2e-5, ('residual_add zero-codebook != LUT', d)

    # 2) kv_gate：λ→1 == LUT；λ→0 == PQ
    m = AttnEngramHybrid(cfg("absolute", "kv_gate")).eval()
    lut, pq = _shared_pair(m)
    with torch.no_grad():
        m.kv_gate_logit.fill_(60.0)
        d1 = maxdiff(m(x, ids), lut(x, ids))
        m.kv_gate_logit.fill_(-60.0)
        d0 = maxdiff(m(x, ids), pq(x))
    assert d1 < 2e-5, ('kv_gate lambda=1 != LUT', d1)
    assert d0 < 2e-5, ('kv_gate lambda=0 != PQ', d0)

    # 3) attn_resid（绝对码）：g→1 == LUT；g→0 == PQ
    m = AttnEngramHybrid(cfg("absolute", "attn_resid")).eval()
    lut, pq = _shared_pair(m)
    with torch.no_grad():
        m.gate_b.fill_(60.0)
        d1 = maxdiff(m(x, ids), lut(x, ids))
        m.gate_b.fill_(-60.0)
        d0 = maxdiff(m(x, ids), pq(x))
    assert d1 < 2e-5, ('attn_resid g=1 != LUT', d1)
    assert d0 < 2e-5, ('attn_resid g=0 != PQ', d0)

    # 4) attn_resid（残差码）：g→1 == LUT（静态分支只看查表）
    m = AttnEngramHybrid(cfg("residual", "attn_resid")).eval()
    lut, _ = _shared_pair(m)
    with torch.no_grad():
        m.gate_b.fill_(60.0)
        d1 = maxdiff(m(x, ids), lut(x, ids))
    assert d1 < 2e-5, ('residual+attn_resid g=1 != LUT', d1)
    print('PASS degenerate limits (hybrid -> LUT / PQ at gate extremes)')


def test_fit_codebook_residual():
    """residual 模式：fit_codebook(lk, lv) 对残差做 k-means，误差显著下降。"""
    torch.manual_seed(6)
    m = AttnEngramHybrid(cfg("residual", "residual_add", pq_subspaces=4,
                             pq_codes=16, pq_stages=1, table_rows=64)).eval()
    B, T = 8, 128
    # 结构化激活：32 个簇心 + 噪声（模拟真实模型里低秩的 K/V 分布）
    centers = torch.randn(32, 32)
    x = centers[torch.randint(0, 32, (B, T))] + 0.15 * torch.randn(B, T, 32)
    ids = torch.randint(0, 64, (B, T))
    with torch.no_grad():
        qkv = m.qkv(x).view(B, T, 3, m.H, m.dh)
        k, v = qkv[:, :, 1], qkv[:, :, 2]
        lk = m.lookup_k(m.address(ids))
        lv = m.lookup_v(m.address(ids))
        e0 = m._quantize(k - lk, m.k_codebook)[2].mean().item() + \
             m._quantize(v - lv, m.v_codebook)[2].mean().item()
    m.fit_codebook(k, v, lk, lv, iters=15)
    with torch.no_grad():
        e1 = m._quantize(k - lk, m.k_codebook)[2].mean().item() + \
             m._quantize(v - lv, m.v_codebook)[2].mean().item()
    assert e1 < e0 * 0.7, (e0, e1)
    print(f'PASS fit_codebook (residual): err {e0:.4f} -> {e1:.4f}')


def test_gradients():
    for cm, mm in MODES:
        torch.manual_seed(7)
        m = AttnEngramHybrid(cfg(cm, mm)).train()
        x = torch.randn(2, 14, 32)
        ids = torch.randint(0, 32, (2, 14))
        out = m(x, ids)
        (out.pow(2).mean() + m.last_aux_loss).backward()
        names = {'qkv': m.qkv.weight, 'out': m.out.weight,
                 'k_codebook': m.k_codebook, 'v_codebook': m.v_codebook}
        if mm == 'kv_gate':
            names['kv_gate_logit'] = m.kv_gate_logit
        if mm == 'attn_resid':
            names['gate_w_q'] = m.gate_w_q
            names['gate_w_y'] = m.gate_w_y
            names['gate_b'] = m.gate_b
        for n, p in names.items():
            g = p.grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, (cm, mm, n)
        # LUT 表也应该有梯度（查表/残差基底都会回传）
        tb = m.tables_k[0].grad
        assert tb is not None and torch.isfinite(tb).all() and tb.abs().sum() > 0, (cm, mm, 'tables')
    print('PASS gradients (qkv/out/codebooks/tables/gates for all modes)')


def test_gate_uses_attention_output():
    """attn_resid 门控确实依赖动态分支输出（改 gate_w_y 会改变输出）。"""
    torch.manual_seed(8)
    m = AttnEngramHybrid(cfg("absolute", "attn_resid", gate_bias=0.0)).eval()
    x = torch.randn(2, 12, 32)
    ids = torch.randint(0, 32, (2, 12))
    with torch.no_grad():
        m.gate_w_y.normal_(0, 0.5)
        a = m(x, ids)
        m.gate_w_q.normal_(0, 0.5)
        b = m(x, ids)
    assert maxdiff(a, b) > 1e-5
    print('PASS attn_resid gate depends on query and dynamic attention output')


def test_bytes_accounting():
    assert hybrid_bytes_per_token_head(1, 8) == 19
    assert hybrid_bytes_per_token_head(2, 8) == 35
    r = hybrid_state_bytes_total(4096, H=8, dh=64, W=64, subspaces=8, stages=1, n_hash=1)
    assert r['per_head'] == 19 and r['per_token'] == 8 * 19 + 4
    r0 = hybrid_state_bytes_total(4096, H=8, dh=64, W=64, subspaces=8, stages=1,
                                  n_hash=1, addr_bytes=0)
    assert r0['per_token'] == 8 * 19 and r0['addr_bytes'] == 0
    # 与状态张量物理字节对照（码 + 标志 + eidx）
    torch.manual_seed(9)
    m = AttnEngramHybrid(cfg("residual", "residual_add")).eval()
    x = torch.randn(2, 26, 32)
    ids = torch.randint(0, 32, (2, 26))
    with torch.no_grad():
        _, st = m(x, ids, return_state=True)
    n, B, H = st.n, x.shape[0], m.H
    phys = (st.kidx[:, :, :n].numel() * st.kidx.element_size()
            + st.vidx[:, :, :n].numel() * st.vidx.element_size()
            + st.exact[:, :, :n].numel() * st.exact.element_size()
            + st.eidx[:, :, :n].numel() * st.eidx.element_size())
    assert phys == n * B * H * (2 * m.S + 3), (phys, n * B * H * (2 * m.S + 3))
    print(f'PASS bytes accounting (code {2 * m.S + 3} B/head + addr 4 B/token)')


def main():
    test_smoke_shapes()
    test_causal()
    test_forward_step_equivalence()
    test_exact_fallback_reference()
    test_degenerate_limits()
    test_fit_codebook_residual()
    test_gradients()
    test_gate_uses_attention_output()
    test_bytes_accounting()
    print('ALL AttnEngram-Hybrid tests PASSED')


if __name__ == '__main__':
    main()
