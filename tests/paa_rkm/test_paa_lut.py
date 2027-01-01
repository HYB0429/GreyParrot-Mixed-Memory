"""AttnEngram-LUT（查表式 AttnEngram）测试。

覆盖：
  * 地址：确定性、与朴素哈希逐项比对、范围 [0,M)、层独立、ngram 语义、prefetch
  * 表：素数行数、参数量公式、多头哈希取平均
  * 数值：与逐位置手算参考（窗口精确 + 窗口外查表）逐项一致
  * 因果性、forward == step（prefill 衔接 + 从头逐步）、多种 ngram / n_hash
  * 窗口外 KV 确实来自表（改表行 → 历史位置输出变）
  * 梯度：qkv/out 与访问到的表行有梯度，未访问行为 0（稀疏更新）
  * 字节账：历史 KV 状态 0 B，只有窗口 + 地址
"""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))

import numpy as np
import torch

from greyparrot.paa_lut import (
    AttnEngramLUT, PAALUTConfig, lut_table_sizes,
    lut_table_params, lut_table_bytes, lut_state_bytes_total,
)


def maxdiff(a, b):
    return float((a - b).abs().max().item())


def cfg(**kw):
    base = dict(d_model=32, n_heads=2, window=3, ngram=2, table_rows=17,
                n_hash=1, vocab_bound=32, pad_id=0, seed=0, layer_id=0,
                use_rel_pos=True)
    base.update(kw)
    return PAALUTConfig(**base)


# ---------------------------------------------------------------------------
def test_address_reference():
    torch.manual_seed(0)
    m = AttnEngramLUT(cfg(ngram=3, n_hash=2, table_rows=19, layer_id=2)).eval()
    ids = torch.randint(0, 32, (2, 8))
    addr = m.address(ids)
    assert addr.shape == (2, 8, 2)
    sizes = m.table_sizes
    assert len(sizes) == 2 and sizes[0] != sizes[1]
    assert all(s >= 19 for s in sizes)
    for j, s in enumerate(sizes):
        assert int(addr[..., j].min()) >= 0 and int(addr[..., j].max()) < s
    # 朴素参考（整数溢出与 torch int64 一致：用 np.int64 + errstate）
    mult = m.multipliers.tolist()
    for b in range(2):
        for t in range(8):
            toks = [int(ids[b, t - k]) if t - k >= 0 else 0 for k in range(3)]
            with np.errstate(over='ignore'):
                mix = np.int64(toks[0]) * np.int64(mult[0])
                for k in (1, 2):
                    mix = np.bitwise_xor(mix, np.int64(toks[k]) * np.int64(mult[k]))
                for h, s in enumerate(sizes):
                    ref = int(np.int64(mix % np.int64(s)))
                    assert int(addr[b, t, h]) == ref, (b, t, h)
    # 确定性 + 预取
    a2, km, vm = m.prefetch(ids)
    assert torch.equal(a2, addr)
    assert maxdiff(km, m.lookup_k(addr)) < 1e-7
    assert maxdiff(vm, m.lookup_v(addr)) < 1e-7
    # 不同层乘子不同 → 地址不同
    m2 = AttnEngramLUT(cfg(ngram=3, n_hash=2, table_rows=19, layer_id=3)).eval()
    assert not torch.equal(m2.address(ids), addr)
    # step 地址 == 整段地址
    tail = torch.full((2, 2), 0, dtype=torch.long)
    for t in range(8):
        a_step = m.address_step(ids[:, t], tail)
        assert torch.equal(a_step, addr[:, t]), t
        tail = m.advance_tail(ids[:, t], tail)
    print('PASS address (manual reference, determinism, prefetch, step)')


def test_ngram_semantics():
    torch.manual_seed(1)
    ids = torch.randint(0, 32, (2, 6))
    m1 = AttnEngramLUT(cfg(ngram=1)).eval()
    m2 = AttnEngramLUT(cfg(ngram=2)).eval()
    ids2 = ids.clone()
    ids2[:, 0] = (ids2[:, 0] + 1) % 32
    # ngram=1：位置 t 地址只依赖 x_t → 改 x_0 不影响 t>0
    assert torch.equal(m1.address(ids)[:, 1:], m1.address(ids2)[:, 1:])
    # ngram=2：位置 1 的地址含 x_0 → 会改变
    assert not torch.equal(m2.address(ids)[:, 1], m2.address(ids2)[:, 1])
    # ngram=2：位置 t 地址不受未来 token 影响
    ids3 = ids.clone()
    ids3[:, 3:] = torch.randint(0, 32, ids3[:, 3:].shape)
    assert torch.equal(m2.address(ids)[:, :3], m2.address(ids3)[:, :3])
    print('PASS ngram semantics (dependency window + causality of address)')


def test_manual_attention_reference():
    """逐位置手算：窗口内用精确 k/v（带 rel bias），窗口外用查表 K/V（无 rel bias）。"""
    torch.manual_seed(2)
    W = 3
    m = AttnEngramLUT(cfg(window=W, ngram=2, table_rows=23, n_hash=1)).eval()
    x = torch.randn(1, 7, 32)
    ids = torch.randint(0, 32, (1, 7))
    with torch.no_grad():
        out = m(x, ids)
        qkv = m.qkv(x).view(1, 7, 3, 2, 16)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        addr = m.address(ids)
        km = m.lookup_k(addr)                                   # (1,7,2,16)
        vm = m.lookup_v(addr)
        kmn = km / (km.pow(2).sum(-1, keepdim=True).sqrt() + 1e-6)
        y = torch.zeros(1, 7, 2, 16)
        for t in range(7):
            for h in range(2):
                logits = []
                vals = []
                for j in range(t + 1):
                    if j > t - W:                               # 窗口内：精确
                        lg = float((q[0, t, h] * k[0, j, h]).sum())
                        if m.cfg.use_rel_pos:
                            lg += float(m.rel_bias[t - j])
                        vals.append(v[0, j, h])
                    else:                                       # 窗口外：查表
                        lg = float((q[0, t, h] * kmn[0, j, h]).sum())
                        vals.append(vm[0, j, h])
                    logits.append(lg)
                att = torch.softmax(torch.tensor(logits), dim=0)
                y[0, t, h] = sum(att[i] * vals[i] for i in range(len(vals)))
        ref = m.out(y.reshape(1, 7, 32))
    assert maxdiff(out, ref) < 2e-5, maxdiff(out, ref)
    print('PASS manual attention reference (window exact + history lookup)')


def test_history_reads_table():
    """窗口外位置确实读表：改某表行，窗口外的查询输出会变，窗口内的不变。"""
    torch.manual_seed(3)
    W = 3
    m = AttnEngramLUT(cfg(window=W, table_rows=31)).eval()
    x = torch.randn(1, 8, 32)
    ids = torch.randint(0, 32, (1, 8))
    with torch.no_grad():
        base = m(x, ids)
        addr0 = int(m.address(ids)[0, 0, 0])
        m.tables_k[0][addr0] += 1.0
        m.tables_v[0][addr0] += 1.0
        alt = m(x, ids)
    # 位置 t 读到 token0 的查表 KV 当且仅当 0 <= t-W ⇔ t >= W
    assert maxdiff(alt[:, :W], base[:, :W]) < 1e-6, '窗口内不应受表影响'
    assert maxdiff(alt[:, W:], base[:, W:]) > 1e-4, '窗口外应从表读到改动'
    print('PASS history reads the KV table (window untouched, history changes)')


def test_causal():
    torch.manual_seed(4)
    m = AttnEngramLUT(cfg(window=3, table_rows=29)).eval()
    x = torch.randn(2, 14, 32)
    ids = torch.randint(0, 32, (2, 14))
    k = 7
    x2, ids2 = x.clone(), ids.clone()
    x2[:, k:] = torch.randn_like(x2[:, k:])
    ids2[:, k:] = torch.randint(0, 32, ids2[:, k:].shape)
    with torch.no_grad():
        a = m(x, ids)
        b = m(x2, ids2)
    assert maxdiff(a[:, :k], b[:, :k]) < 1e-6
    print('PASS causal (future x / future token ids cannot change past outputs)')


def test_forward_step_equivalence():
    for ngram, n_hash in ((1, 1), (2, 1), (3, 1), (2, 3)):
        torch.manual_seed(5)
        m = AttnEngramLUT(cfg(window=4, ngram=ngram, n_hash=n_hash,
                              table_rows=29)).eval()
        x = torch.randn(2, 17, 32)
        ids = torch.randint(0, 32, (2, 17))
        with torch.no_grad():
            full = m(x, ids)
            # prefill → step 衔接
            for cut in (2, 6, 11):
                y1, st = m(x[:, :cut], ids[:, :cut], return_state=True)
                outs = [y1]
                for t in range(cut, 17):
                    ot, st = m.step(x[:, t], ids[:, t], st, position=t)
                    outs.append(ot)
                d = maxdiff(torch.cat(outs, 1), full)
                assert d < 2e-5, (ngram, n_hash, cut, d)
            # 完全从头 step
            st, outs = None, []
            for t in range(17):
                ot, st = m.step(x[:, t], ids[:, t], st, position=t)
                outs.append(ot)
            assert maxdiff(torch.cat(outs, 1), full) < 2e-5
        print(f'PASS forward == step (ngram={ngram}, n_hash={n_hash})')


def test_gradients_and_sparse_table_update():
    torch.manual_seed(6)
    W = 3
    m = AttnEngramLUT(cfg(window=W, table_rows=31, ngram=2)).train()
    x = torch.randn(1, 9, 32, requires_grad=True)
    ids = torch.randint(0, 32, (1, 9))
    out = m(x, ids)
    out.pow(2).mean().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0
    assert float(m.qkv.weight.grad.abs().sum()) > 0
    assert float(m.out.weight.grad.abs().sum()) > 0
    # 表：只有被查到的行有梯度（Engram 的稀疏更新特性）
    addr = m.address(ids)[0, :, 0].tolist()
    used = set(addr[:9 - W])                     # 位置 j <= t-W（t<=8）会被查表
    gk = m.tables_k[0].grad.abs().sum(-1).sum(-1)   # (M,)
    gv = m.tables_v[0].grad.abs().sum(-1).sum(-1)
    nz_k = set(torch.nonzero(gk > 0).flatten().tolist())
    nz_v = set(torch.nonzero(gv > 0).flatten().tolist())
    assert nz_k == used, (sorted(nz_k), sorted(used))
    assert nz_v == used
    assert len(used) < int(m.table_sizes[0])
    print(f'PASS gradients (table rows updated: {len(used)}/{m.table_sizes[0]} — sparse)')


def test_table_accounts():
    sizes = lut_table_sizes(1000, 3)
    assert len(sizes) == 3 and len(set(sizes)) == 3 and all(s >= 1000 for s in sizes)
    params = lut_table_params(1000, 3, H=4, dh=64, layers=2)
    assert params == 2 * sum(sizes) * 2 * 4 * 64
    assert lut_table_bytes(1000, 3, 4, 64, 2, 4) == params * 4
    m = AttnEngramLUT(cfg(table_rows=101, n_hash=2))
    pc = m.param_count()
    assert pc['table_params'] == sum(m.table_sizes) * 2 * 2 * 16   # ΣM_h × K/V × H × dh
    assert pc['dense_params'] + pc['table_params'] == pc['total_params']
    # 字节账：历史 KV = 0，只有窗口 + 地址
    b = lut_state_bytes_total(T=4096, H=8, dh=64, W=64, n_hash=1)
    assert b['kv_bytes'] == 0 and b['per_token'] == 4
    b0 = lut_state_bytes_total(T=4096, H=8, dh=64, W=64, n_hash=1, addr_bytes=0)
    assert b0['addr_bytes'] == 0 and b0['per_token'] == 0
    print(f'PASS table/cache accounts (history KV 0 B; addr 4 B/token or 0 if recomputed)')


if __name__ == "__main__":
    test_address_reference()
    test_ngram_semantics()
    test_manual_attention_reference()
    test_history_reads_table()
    test_causal()
    test_forward_step_equivalence()
    test_gradients_and_sparse_table_update()
    test_table_accounts()
    print("\nALL AttnEngram-LUT TESTS PASSED")
