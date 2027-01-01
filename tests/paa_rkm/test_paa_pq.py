"""AttnEngram-PQ（乘积量化码本）测试：编码/解码、数值一致性、流式等价、梯度、字节账。"""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))

import copy
import torch
from greyparrot.paa_pq import (
    AttnEngramPQ, PAAPQConfig,
    pq_bytes_per_token_head, pq_state_bytes_total,
)


def cfg(threshold=1e9, stages=1, G=4, C=32):
    return PAAPQConfig(d_model=64, n_heads=4, window=8,
                       pq_subspaces=G, pq_codes=C, pq_stages=stages,
                       fallback_threshold=threshold, recon_weight=0.5,
                       internal_norm=True, use_rel_pos=True)


def maxdiff(a, b):
    return float((a - b).abs().max().item())


def test_codec_roundtrip():
    torch.manual_seed(1)
    m = AttnEngramPQ(cfg())
    k = torch.randn(2, 30, m.H, m.dh)
    idx, rec, err = m._quantize(k, m.k_codebook)
    rec2 = m._dequantize(idx, m.k_codebook)
    assert maxdiff(rec, rec2) < 1e-6, maxdiff(rec, rec2)
    # 误差定义与重建一致
    err2 = (k - rec2.float()).pow(2).mean(-1)
    assert maxdiff(err, err2) < 1e-6
    # idx 形状 (..., H, S) 且落在码本范围内
    assert idx.shape == (2, 30, m.H, m.S)
    assert idx.dtype == torch.uint8
    assert int(idx.max()) < m.C
    print('PASS codec roundtrip (quantize == dequantize)')


def test_causal():
    torch.manual_seed(2)
    m = AttnEngramPQ(cfg()).eval()
    x = torch.randn(2, 24, 64)
    with torch.no_grad():
        a = m(x)
        x2 = x.clone()
        x2[:, 12:] = torch.randn_like(x2[:, 12:])
        b = m(x2)
    assert maxdiff(a[:, :12], b[:, :12]) < 1e-6
    print('PASS causal')


def test_forward_step_equivalence():
    torch.manual_seed(3)
    for thr in (1e9, 0.0, 0.15):        # 全压缩 / 全 exact / 混合
        m = AttnEngramPQ(cfg(threshold=thr)).eval()
        x = torch.randn(2, 41, 64)
        with torch.no_grad():
            full = m(x)
            for cut in (3, 8, 17, 25):
                y1, st = m(x[:, :cut], return_state=True)
                outs = [y1]
                for t in range(cut, x.shape[1]):
                    o, st = m.step(x[:, t:t + 1], st, position=t)
                    outs.append(o)
                y = torch.cat(outs, 1)
                d = maxdiff(y, full)
                assert d < 3e-5, (thr, cut, d)
                # step 结束后继续 forward 也一致
                st2 = copy.deepcopy(st)
                # 状态计数应等于已缓存 token 数
                assert int(st.n) == max(0, x.shape[1] - m.cfg.window)
        print(f'PASS forward == step (threshold={thr})')


def test_exact_fallback_reference():
    """阈值=0 → 全部 exact；输出应等于「窗口外 normed-k、窗口内 raw-k」的精确注意力。"""
    torch.manual_seed(4)
    m = AttnEngramPQ(cfg(threshold=0.0)).eval()
    x = torch.randn(2, 33, 64)
    B, T, _ = x.shape
    H, dh, W = m.H, m.dh, m.cfg.window
    with torch.no_grad():
        out, st = m(x, return_state=True)
        assert int(st.exact[:, :, :st.n].sum()) == st.n * B * H
        assert int(st.eused) == st.n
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
        assert maxdiff(out, ref) < 2e-5, maxdiff(out, ref)
    print('PASS exact fallback == precise attention')


def test_kmeans_fit_and_residual():
    torch.manual_seed(5)
    # 合成结构数据：32 个簇心 + 噪声
    centers = torch.randn(32, 16)
    assign = torch.randint(0, 32, (2048,))
    data = centers[assign] + 0.05 * torch.randn(2048, 16)

    # 构造符合 (B,T,H,dh) 的数据
    B, T = 8, 256
    kk = data[:B * T].view(B, T, 1, 16).expand(B, T, 4, 16).contiguous()
    kk = kk + 0.02 * torch.randn_like(kk)
    vv = centers[torch.randint(0, 32, (B * T,))].view(B, T, 1, 16).expand(B, T, 4, 16).contiguous()
    vv = vv + 0.02 * torch.randn_like(vv)

    m1 = AttnEngramPQ(cfg(stages=1, C=16, G=4))
    with torch.no_grad():
        e_before = m1._quantize(kk, m1.k_codebook)[2].mean().item()
    m1.fit_codebook(kk, vv, iters=15)
    with torch.no_grad():
        e_after1 = m1._quantize(kk, m1.k_codebook)[2].mean().item()
    assert e_after1 < e_before * 0.5, (e_before, e_after1)

    m2 = AttnEngramPQ(cfg(stages=2, C=16, G=4))
    m2.fit_codebook(kk, vv, iters=15)
    with torch.no_grad():
        e_after2 = m2._quantize(kk, m2.k_codebook)[2].mean().item()
    assert e_after2 < e_after1, (e_after1, e_after2)
    print(f'PASS kmeans fit: {e_before:.4f} -> {e_after1:.4f} (s1) -> {e_after2:.4f} (s2)')


def test_gradients():
    torch.manual_seed(6)
    m = AttnEngramPQ(cfg()).train()
    x = torch.randn(2, 20, 64)
    out = m(x)
    loss = out.pow(2).mean() + m.last_aux_loss
    loss.backward()
    for name, p in (('qkv', m.qkv.weight), ('out', m.out.weight),
                    ('k_codebook', m.k_codebook), ('v_codebook', m.v_codebook)):
        g = p.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    print('PASS gradients flow to qkv/out/codebooks')


def test_bytes_accounting():
    assert pq_bytes_per_token_head(1, 8) == 19
    assert pq_bytes_per_token_head(2, 8) == 35
    assert pq_bytes_per_token_head(1, 8, exact=True, dh=32) == 2 * 32 * 4 + 3
    r = pq_state_bytes_total(4096, H=8, dh=32, W=64, subspaces=8, stages=1)
    assert r['per_head'] == 19 and r['per_token'] == 152

    torch.manual_seed(7)
    m = AttnEngramPQ(cfg(threshold=1e9)).eval()
    x = torch.randn(2, 24, 64)
    with torch.no_grad():
        _, st = m(x, return_state=True)
    n, B, H = st.n, x.shape[0], m.H
    # 逻辑字节
    lg = m.state_logical_bytes(st)
    assert lg['exact_entries'] == 0
    assert lg['cache'] == n * B * H * (2 * m.S + 3), lg
    # 物理状态字节（只算码 + flag + eidx 张量）
    phys = (st.kidx[:, :, :n].numel() * st.kidx.element_size()
            + st.vidx[:, :, :n].numel() * st.vidx.element_size()
            + st.exact[:, :, :n].numel() * st.exact.element_size()
            + st.eidx[:, :, :n].numel() * st.eidx.element_size())
    assert phys == lg['cache'], (phys, lg['cache'])
    print(f'PASS bytes accounting: {2 * m.S + 3} B/head, state={lg["cache"]} B')


def main():
    test_codec_roundtrip()
    test_causal()
    test_forward_step_equivalence()
    test_exact_fallback_reference()
    test_kmeans_fit_and_residual()
    test_gradients()
    test_bytes_accounting()
    print('ALL AttnEngram-PQ tests PASSED')


if __name__ == '__main__':
    main()
