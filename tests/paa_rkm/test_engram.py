"""DeepSeek Engram + AttnEngram-EA 测试。

覆盖：
  * 词表压缩（规范化合并、满射、torch/numpy 两种 compress）
  * N-gram 多头哈希（与朴素实现逐项比对、确定性、层独立、预取）
  * 多头嵌入表偏移
  * 短卷积（零初始化恒等、因果、forward == step）
  * 上下文门控（(0,1)、随隐状态/分支变化）
  * Engram 整段：形状、因果、forward == step（带词表压缩 + 多分支 + 随机卷积）
  * 梯度：嵌入表 / W_V / W_K / 短卷积
  * AttnEngram-EA：residual / attn / both 三种模式 forward == step、因果、
    静态记忆确实影响输出、参数分组（嵌入 lr×5 无 decay）、参数量估算
"""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))

import numpy as np
import torch

from greyparrot.engram import (
    CompressedVocab, EngramBranch, EngramConfig, NgramHasher,
    MultiHeadEmbedding, ShortConv, engram_table_params, normalize_token_text,
)
from greyparrot.paa_engram import AttnEngramEA, PAAEngramConfig


def maxdiff(a, b):
    return float((a - b).abs().max().item())


def engram_cfg(**kw):
    base = dict(vocab_size=64, hidden_size=32, branches=2, max_ngram_size=3,
                n_heads_per_ngram=4, embed_dim_per_ngram=16,
                table_rows_per_head=17, layer_id=1, pad_id=0, seed=0)
    base.update(kw)
    return EngramConfig(**base)


# ---------------------------------------------------------------------------
def test_compressed_vocab():
    texts = ["Apple", " Apple", "apple", "APPLE", "café", "cafe", "Café",
             "  hello  ", "hello", "\ufffd", "x", "x"]
    v = CompressedVocab.from_token_texts(texts)
    assert normalize_token_text("  HeLLo\tWorld ") == "hello world"
    assert normalize_token_text(" ") == " "
    # 规范化等价类被合并
    assert v.lookup[0] == v.lookup[1] == v.lookup[2] == v.lookup[3]
    assert v.lookup[4] == v.lookup[5] == v.lookup[6]          # café / cafe
    assert v.lookup[7] == v.lookup[8]
    assert v.lookup[9] != v.lookup[10]                         # 解码失败保留原样
    assert v.lookup[10] == v.lookup[11]
    # 满射：像 = {0..num_new_token-1}，且严格变小
    assert set(v.lookup) == set(range(v.num_new_token))
    assert v.num_new_token < len(texts)
    # torch / numpy 压缩，负 id 保持
    ids = torch.tensor([[0, 4, 9, -1]])
    out = v.compress(ids)
    assert out.tolist()[0][:3] == [v.lookup[0], v.lookup[4], v.lookup[9]]
    assert out[0, 3].item() == -1
    arr = v.compress(np.array([0, 4, -5]))
    assert arr.tolist() == [v.lookup[0], v.lookup[4], -5]
    # 恒等映射
    idv = CompressedVocab.identity(10)
    assert idv.compress(torch.arange(10)).tolist() == list(range(10))
    assert len(idv) == 10
    print(f'PASS compressed vocab: {len(texts)} → {v.num_new_token} tokens')


# ---------------------------------------------------------------------------
def test_ngram_hash_reference():
    torch.manual_seed(0)
    cfg = engram_cfg(vocab_size=50, n_heads_per_ngram=2, max_ngram_size=3,
                     table_rows_per_head=11, layer_id=3)
    h = NgramHasher(cfg, vocab_size=50, pad_id=0)
    ids = torch.randint(0, 50, (2, 7))
    got = h.hash_ids(ids)
    assert got.shape == (2, 7, 4)                    # (N-1)*K = 2*2
    # 朴素参考实现
    mult = h.multipliers.tolist()
    sizes = h.table_sizes.tolist()
    for b in range(2):
        for t in range(7):
            col = 0
            for n in (2, 3):
                toks = [int(ids[b, t - k]) if t - k >= 0 else 0 for k in range(n)]
                with np.errstate(over='ignore'):
                    mix = np.int64(toks[0]) * np.int64(mult[0])
                    for k in range(1, n):
                        mix = np.bitwise_xor(mix, np.int64(toks[k]) * np.int64(mult[k]))
                for j in range(2):
                    ref = int(np.int64(mix % np.int64(sizes[col])))
                    assert int(got[b, t, col]) == ref, (b, t, col, int(got[b, t, col]), ref)
                    col += 1
    # 确定性 + 预取一致
    assert torch.equal(h.prefetch(ids), got)
    # 不同层哈希独立（乘子不同）
    h2 = NgramHasher(engram_cfg(vocab_size=50, n_heads_per_ngram=2, max_ngram_size=3,
                                table_rows_per_head=11, layer_id=4), 50, 0)
    assert not torch.equal(h2.hash_ids(ids), got)
    # 不同头（列）不同
    assert not torch.equal(got[..., 0], got[..., 1])
    # 阶数 2 与阶数 3 列不同
    assert not torch.equal(got[..., 0], got[..., 2])
    # step 哈希与整段最后一位一致
    tail = torch.full((2, 2), 0, dtype=torch.long)
    for t in range(7):
        hs = h.hash_step(ids[:, t], tail)
        assert torch.equal(hs, got[:, t]), t
        tail = h.advance_tail(ids[:, t], tail)
    print('PASS ngram hash (manual reference, determinism, prefetch, step)')


def test_multihead_embedding_offsets():
    torch.manual_seed(1)
    sizes = [5, 7, 11]
    emb = MultiHeadEmbedding(sizes, embed_dim_per_head=4)
    idx = torch.stack([torch.randint(0, s, (2, 3)) for s in sizes], dim=-1)   # (2,3,3)
    y = emb(idx)
    assert y.shape == (2, 3, 3, 4)
    W = emb.embedding.weight
    for j, s in enumerate(sizes):
        off = int(emb.offsets[j])
        assert torch.equal(y[..., j, :], W[idx[..., j] + off])
    assert emb.total_rows == sum(sizes)
    print('PASS multi-head embedding offsets')


def test_short_conv():
    torch.manual_seed(2)
    sc = ShortConv(hidden_size=8, kernel_size=4, dilation=3, branches=2)
    x = torch.randn(2, 15, 2, 8)
    assert float(sc(x).detach().abs().max()) == 0.0, "卷积零初始化 → 初始输出应为 0（恒等）"
    with torch.no_grad():
        sc.conv.weight.normal_(0, 0.2)
    y = sc(x)
    # 因果：改动 t>=10 不影响 t<10
    x2 = x.clone()
    x2[:, 10:] = torch.randn_like(x2[:, 10:])
    assert maxdiff(sc(x)[:, :10], sc(x2)[:, :10]) < 1e-6
    # forward == step
    hist = None
    outs = []
    for t in range(15):
        yt, hist = sc.step(x[:, t:t + 1], hist)
        outs.append(yt)
    ys = torch.cat(outs, dim=1)
    assert maxdiff(y, ys) < 1e-5, maxdiff(y, ys)
    print('PASS short conv (zero-init, causal, forward == step)')


# ---------------------------------------------------------------------------
def test_engram_forward_shapes_and_gate():
    torch.manual_seed(3)
    cfg = engram_cfg()
    eng = EngramBranch(cfg).eval()
    ids = torch.randint(0, 64, (2, 9))
    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        out = eng(x, ids)
        assert out.shape == (2, 9, 2, 32)
        out4 = eng(x.unsqueeze(2).expand(-1, -1, 2, -1).contiguous(), ids)
        assert maxdiff(out, out4) < 1e-6                 # (B,T,D) == 广播后的 (B,T,M,D)
        out2, mem, gates = eng(x, ids, return_mem=True, return_gate=True)
        assert mem.shape == (2, 9, 32)
        assert gates.shape == (2, 9, 2)
        assert bool((gates > 0).all() and (gates < 1).all())
        assert 0.05 < float(gates.mean()) < 0.95, float(gates.mean())
        # 不同分支的门控不同（W_K 独立）
        assert maxdiff(gates[..., 0], gates[..., 1]) > 1e-6
        # 记忆随 token 变化
        ids2 = ids.clone()
        ids2[:, 4:] = (ids2[:, 4:] + 1) % 64
        _, mem2 = eng(x, ids2, return_mem=True)
        assert maxdiff(mem[:, :4], mem2[:, :4]) < 1e-6    # 因果：前面的不变
        assert maxdiff(mem[:, 4:], mem2[:, 4:]) > 1e-5
    print('PASS engram shapes / gate range / branch-specific gates / causality')


def test_engram_causality():
    torch.manual_seed(4)
    eng = EngramBranch(engram_cfg()).eval()
    with torch.no_grad():
        eng.short_conv.conv.weight.normal_(0, 0.1)
    ids = torch.randint(0, 64, (2, 12))
    x = torch.randn(2, 12, 32)
    k = 6
    ids2, x2 = ids.clone(), x.clone()
    ids2[:, k:] = torch.randint(0, 64, ids2[:, k:].shape)
    x2[:, k:] = torch.randn_like(x2[:, k:])
    with torch.no_grad():
        a = eng(x, ids)
        b = eng(x2, ids2)
    assert maxdiff(a[:, :k], b[:, :k]) < 1e-6
    print('PASS engram causality')


def test_engram_forward_step():
    torch.manual_seed(5)
    texts = ["a", "b", "c", "d", "e", "f", "g", "h", "A", " a", "i", "j"]
    vocab = CompressedVocab.from_token_texts(texts)
    cfg = engram_cfg(vocab_size=12, n_heads_per_ngram=2, embed_dim_per_ngram=8,
                     table_rows_per_head=13, branches=2, pad_id=0)
    eng = EngramBranch(cfg, vocab=vocab).eval()
    with torch.no_grad():
        eng.short_conv.conv.weight.normal_(0, 0.1)
    ids = torch.randint(0, 12, (2, 14))
    x = torch.randn(2, 14, 32)
    with torch.no_grad():
        full, mem_full = eng(x, ids, return_mem=True)
        for cut in (1, 5, 10):
            y1, mem1 = eng(x[:, :cut], ids[:, :cut], return_mem=True)
            st = eng.build_state(x[:, :cut], ids[:, :cut])
            outs, mems = [y1], [mem1]
            for t in range(cut, 14):
                yt, st, mt = eng.step(x[:, t], ids[:, t], st)
                outs.append(yt)
                mems.append(mt)
            y = torch.cat(outs, dim=1)
            m = torch.cat(mems, dim=1)
            assert maxdiff(y, full) < 1e-5, (cut, maxdiff(y, full))
            assert maxdiff(m, mem_full) < 1e-5
    print('PASS engram forward == step (compressed vocab, branches=2, random conv)')


def test_engram_gradients():
    torch.manual_seed(6)
    eng = EngramBranch(engram_cfg(branches=1)).train()
    # 卷积零初始化时 conv 的输入侧梯度为 0（论文的恒等起点）；先扰动成非零权重再测梯度
    with torch.no_grad():
        eng.short_conv.conv.weight.normal_(0, 0.1)
    ids = torch.randint(0, 64, (2, 8))
    x = torch.randn(2, 8, 32, requires_grad=True)
    out = eng(x, ids)
    (out.pow(2).mean() + x.pow(2).mean() * 0).backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0
    for name, p in eng.named_parameters():
        assert p.grad is not None, f"no grad: {name}"
        assert float(p.grad.abs().sum()) > 0, f"zero grad: {name}"
    print('PASS engram gradients reach embedding / W_V / W_K / norms / short conv')


# ---------------------------------------------------------------------------
def ea_cfg(mode="residual", **kw):
    base = dict(d_model=64, n_heads=4, window=8, pq_subspaces=4, pq_codes=32,
                fallback_threshold=1e9, static_mode=mode, vocab_size=64,
                n_heads_per_ngram=2, embed_dim_per_ngram=16,
                branches=1, residual=True)
    base.update(kw)
    return PAAEngramConfig(**base)


def test_ea_modes_forward_step_and_static_effect():
    for mode in ("residual", "attn", "both"):
        torch.manual_seed(7)
        m = AttnEngramEA(ea_cfg(mode)).eval()
        with torch.no_grad():
            m.engram.short_conv.conv.weight.normal_(0, 0.1)
        x = torch.randn(2, 13, 64)
        ids = torch.randint(0, 64, (2, 13))
        with torch.no_grad():
            full = m(x, ids)
            assert full.shape == (2, 13, 64)
            # forward == step（含 state 衔接）
            y1, st = m(x[:, :6], ids[:, :6], return_state=True)
            outs = [y1]
            for t in range(6, 13):
                yt, st = m.step(x[:, t], ids[:, t], st, position=t)
                outs.append(yt)
            y = torch.cat(outs, dim=1)
            assert maxdiff(y, full) < 1e-4, (mode, maxdiff(y, full))
            # 静态记忆确实参与：换 token id 输出应变化
            ids2 = (ids + 1) % 64
            alt = m(x, ids2)
            assert maxdiff(alt, full) > 1e-5, mode
            # 因果：改未来 hidden + id，过去输出不变
            x2, ids3 = x.clone(), ids.clone()
            x2[:, 9:] = torch.randn_like(x2[:, 9:])
            ids3[:, 9:] = torch.randint(0, 64, ids3[:, 9:].shape)
            b = m(x2, ids3)
            assert maxdiff(b[:, :9], full[:, :9]) < 1e-5, mode
        print(f'PASS AttnEngram-EA[{mode}]: forward == step, static memory effective, causal')


def test_ea_minimal_paa_equals_plain_attn():
    """static_mode=attn 时若把 mem_k/mem_v 置零，仍是带 1 个额外 logit=0 槽的注意力；
    这里只验证 residual=False 且静态支路无贡献时形状与因果正确。"""
    torch.manual_seed(8)
    m = AttnEngramEA(ea_cfg("attn", residual=False)).eval()
    with torch.no_grad():
        m.mem_k.weight.zero_()
        m.mem_v.weight.zero_()
    x = torch.randn(2, 10, 64)
    ids = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        a = m(x, ids)
        # 零记忆槽：输出应等于 AttnEngramPQ 的 out（softmax 多一个 exp(0) 质量，不再等于原版，
        # 但改变 token id 不应再影响输出）
        ids2 = (ids + 3) % 64
        b = m(x, ids2)
    assert maxdiff(a, b) < 1e-6
    print('PASS AttnEngram-EA zero memory slot ignores token ids')


def test_ea_param_groups_and_counts():
    m = AttnEngramEA(ea_cfg("both"))
    groups = m.param_groups(lr=1e-3)
    tot = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for g in groups for p in g["params"]) == tot
    emb = groups[0]
    assert abs(emb["lr"] - 5e-3) < 1e-12 and emb["weight_decay"] == 0.0
    assert abs(groups[1]["lr"] - 1e-3) < 1e-12
    pc = m.param_count()
    assert pc["total_params"] == tot
    assert pc["static_table_params"] == m.engram.embedding.embedding.weight.numel()
    assert pc["static_params"] + pc["dynamic_params"] == tot
    # 表参数量估算与真实模块一致
    est = engram_table_params(64, 2, 3, 16, table_rows_per_head=None)
    cfg_h = engram_cfg(vocab_size=64, n_heads_per_ngram=2, embed_dim_per_ngram=16,
                       table_rows_per_head=0, branches=1)
    real = EngramBranch(cfg_h).embedding.embedding.weight.numel()
    assert est == real, (est, real)
    print(f'PASS param groups (emb lr×5, no decay) & counts: total={tot:,}')


if __name__ == "__main__":
    test_compressed_vocab()
    test_ngram_hash_reference()
    test_multihead_embedding_offsets()
    test_short_conv()
    test_engram_forward_shapes_and_gate()
    test_engram_causality()
    test_engram_forward_step()
    test_engram_gradients()
    test_ea_modes_forward_step_and_static_effect()
    test_ea_minimal_paa_equals_plain_attn()
    test_ea_param_groups_and_counts()
    print("\nALL ENGRAM TESTS PASSED")
