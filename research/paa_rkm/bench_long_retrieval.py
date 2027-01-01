#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""长程检索效率探针（CPU，无需 GPU / 权重 / 训练）：合成 KV 探针。

## 任务

序列长度 T，末尾是 query 位置；距离 query D 处埋一个 needle（key, value）。
用**手工接线的线性投影**（不训练）让注意力天然会做「按 key 检索 value」：

    key 通道 (前 dh 维):  q_proj = s·I,  k_proj = R（绕原点 90° 旋转，R[0:2,0:2] = [[0,-1],[1,0]]）
        query  x = e1                → q = s·e1
        needle x = -e2               → k = R(-e2) = e1     ⇒ q·k = s
        filler x ⊥ {e1,e2}           → k ⊥ e1              ⇒ q·k = 0
        query 自身 x = e1            → k = R e1 = e2       ⇒ q·k = 0
    value 通道 (后 dh 维): v_proj = I；needle 放 value 向量，query 置 0
    out_proj = I

于是 query 位置的注意力权重几乎全落在 needle 上，输出 value 通道 ≈ needle 的 value；
读出 = 与 value 词表（NV 个随机单位向量）做内积取 argmax。

## 对比

    full      全注意力（精确 KV，参照上界）
    window    只看最近 W 个 token（流式滑窗）
    paa       PAALookupFusion（basis top-k 软量化，k-means 初始化 basis）
    pq_*      AttnEngramPQ（乘积量化码本，k-means 拟合）
    lut       AttnEngramLUT（哈希地址查表）
        · 动态任务（Task A）：表是随机的，代表「序列内任意新出现的 KV」——
          查表拿不到这条序列的 needle（这是静态记忆的适用边界，诚实记录）
        · 静态任务（Task B）：把 needle 对应的表行写成 (K=e1, V=value)，代表
          「n-gram 身份 → 已记住的 KV」；考察查表在任意距离的召回与开销
    hyb_*     AttnEngramHybrid（LUT + PQ 结合 + 门控混合）
        · hyb_resadd       = LUT 基底 + PQ 编残差（residual_add）
        · hyb_resadd_g4c64 = 同上但 PQ 低码率（4 子空间 × 64 码，11 B/head）
        · hyb_kvgate       = 绝对码 + KV 空间可学习门控插值 λ（初值 0.5）
        · hyb_attnresid    = 绝对码 + 双分支读出 + 注意力残差门控 g（初值 σ(0)=0.5）
        · hyb_resattn      = 残差码 + 双分支读出 + 注意力残差门控
        · *_static         = 静态任务：把 needle 行写进 LUT 表后再评

## 指标

    - top-1 检索准确率、与真值 value 的余弦相似度（按距离 D / 上下文长度 T）
    - 运行态字节：精确 KV / PQ 码 / 查表地址（用仓内解析函数在 T=32768 处计算）
    - 单次 forward 延迟（CPU，B=1，中位数）

用法：
    python3 research/paa_rkm/bench_long_retrieval.py            # 完整
    python3 research/paa_rkm/bench_long_retrieval.py --quick    # 快速冒烟
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from greyparrot.paa import PAALookupFusion, PAATableConfig
from greyparrot.paa_pq import (AttnEngramPQ, PAAPQConfig,
                               pq_bytes_per_token_head, pq_state_bytes_total)
from greyparrot.paa_lut import (AttnEngramLUT, PAALUTConfig,
                                lut_state_bytes_total)
from greyparrot.paa_hybrid import (AttnEngramHybrid, PAAHybridConfig,
                                   hybrid_state_bytes_total)

D = 128          # d_model
H = 2            # 头数（每头 dh=64；key 通道与前 64 维对齐，value 通道与后 64 维对齐）
DH = D // H
W = 64           # 局部精确窗口
S = 16.0         # q 的缩放：needle logit = S，其余 ≈ 0（T ≤ 4096 时 softmax 权重 > 0.999）
NV = 256         # value 词表大小
NEEDLE_ID, QUERY_ID = 7, 8


# ---------------------------------------------------------------- 基线
class PlainAttn(nn.Module):
    """全注意力 / 纯滑窗（同一套 qkv+out 接线；不做 1/sqrt(d) 缩放，与 PAA 一致）。"""

    def __init__(self, window=None):
        super().__init__()
        self.window = window
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, H, DH)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        logits = torch.einsum('bthd,bjhd->bhtj', q, k)
        jj = torch.arange(T).view(1, -1)
        tt = torch.arange(T).view(-1, 1)
        mask = jj <= tt
        if self.window is not None:
            mask = mask & (jj > tt - self.window)
        logits = logits.masked_fill(~mask[None, None], -1e4)
        att = torch.softmax(logits, dim=-1)
        y = torch.einsum('bhtj,bjhd->bthd', att, v)
        return self.out(y.reshape(B, T, D))


def wire(m: nn.Module):
    """把 qkv / out 投影按探针约定接好（并清零 rel_bias）。适用于所有 mixer。"""
    with torch.no_grad():
        Wq = torch.zeros(3 * D, D)
        R = torch.eye(DH)
        R[0, 0], R[0, 1], R[1, 0], R[1, 1] = 0.0, -1.0, 1.0, 0.0
        I = torch.eye(DH)
        for h in range(H):
            r0 = slice(h * DH, (h + 1) * DH)
            Wq[r0, :DH] = S * I            # q 头 h：s·x[:dh]
            Wq[D + r0.start:D + r0.stop, :DH] = R          # k 头 h：R·x[:dh]
            Wq[2 * D + r0.start:2 * D + r0.stop, DH:] = I  # v 头 h：x[dh:]
        m.qkv.weight.copy_(Wq)
        m.qkv.bias.zero_()
        m.out.weight.copy_(torch.eye(D))
        m.out.bias.zero_()
        if getattr(m, 'rel_bias', None) is not None:
            m.rel_bias.zero_()
    return m


# ---------------------------------------------------------------- 数据
def make_value_table(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(NV, DH, generator=g)
    return V / V.norm(dim=-1, keepdim=True)


def make_batch(B, T, dists, vals, val_emb, seed=0):
    """返回 x (B,T,D)、ids (B,T)、pos (B,)。dists[b] 为 needle 到末尾 query 的距离。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, T, D)

    # value 通道：每个位置一个随机单位向量
    vv = torch.randn(B, T, DH, generator=g)
    vv = vv / vv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., DH:] = vv
    # key 通道：filler 为 64 维均匀单位向量（含 e1 方向分量 → 形成真实的干扰 logit）
    kk = torch.randn(B, T, DH, generator=g)
    kk = kk / kk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    x[..., :DH] = kk

    pos = torch.tensor([T - 1 - int(d) for d in dists], dtype=torch.long)
    b = torch.arange(B)
    x[b, pos, :DH] = 0.0
    x[b, pos, 1] = -1.0                            # needle key-part = -e2 → k = e1
    x[b, pos, DH:] = val_emb[torch.tensor(vals, dtype=torch.long)]
    x[:, -1, :DH] = 0.0
    x[:, -1, 0] = 1.0                              # query key-part = e1 → q = s·e1
    x[:, -1, DH:] = 0.0

    ids = torch.randint(10, 74, (B, T), generator=g)
    ids[b, pos] = NEEDLE_ID
    ids[b, pos - 1] = 100 + b                      # 让每条的 needle 前驱不同（地址不撞）
    ids[:, -1] = QUERY_ID
    return x, ids, pos


def fill_lut_table(m: AttnEngramLUT, ids, pos, vals, val_emb):
    """静态任务：把 (needle 位置地址 → K=e1, V=val) 写进表（模拟已记住的 n-gram 事实）。"""
    with torch.no_grad():
        m.tables_k[0][:, :, 0] = 0.0               # 其余行与 e1 正交 → logit ≈ 0
        addr = m.address(ids)                      # (B,T,n_hash)
        for bi in range(ids.shape[0]):
            row = int(addr[bi, int(pos[bi]), 0])
            m.tables_k[0][row, :, 0] = 1.0
            m.tables_v[0][row] = val_emb[int(vals[bi])].expand(H, DH)


# ---------------------------------------------------------------- 评估
def needs_ids(m):
    return isinstance(m, (AttnEngramLUT, AttnEngramHybrid))


def fwd(m, x, ids):
    return m(x, ids) if needs_ids(m) else m(x)


@torch.no_grad()
def score(m, x, ids, vals, val_emb):
    out = fwd(m, x, ids)
    y = out[:, -1, DH:]
    logits = y @ val_emb.T
    pred = logits.argmax(-1)
    cos = F.cosine_similarity(y, val_emb[torch.tensor(vals, dtype=torch.long)], dim=-1)
    return pred, cos


def fit_pq(m: AttnEngramPQ, val_emb, seed=0):
    g = torch.Generator().manual_seed(seed)
    B, T = 8, 512
    dists = torch.randint(1, 300, (B,), generator=g).tolist()
    vals = torch.randint(0, NV, (B,), generator=g).tolist()
    x, ids, _ = make_batch(B, T, dists, vals, val_emb, seed=seed + 1)
    qkv = m.qkv(x).view(B, T, 3, H, DH)
    m.fit_codebook(qkv[:, :, 1], qkv[:, :, 2], max_samples=4096, seed=0)
    return m


def fit_hybrid(m: AttnEngramHybrid, val_emb, seed=0):
    """用合成数据拟合 hybrid 的 PQ 码本（residual 模式对残差 k−LUT 拟合）。"""
    g = torch.Generator().manual_seed(seed)
    B, T = 8, 512
    dists = torch.randint(1, 300, (B,), generator=g).tolist()
    vals = torch.randint(0, NV, (B,), generator=g).tolist()
    x, ids, _ = make_batch(B, T, dists, vals, val_emb, seed=seed + 1)
    with torch.no_grad():
        qkv = m.qkv(x).view(B, T, 3, H, DH)
        addr = m.address(ids)
        lk = m.lookup_k(addr)
        lv = m.lookup_v(addr)
    m.fit_codebook(qkv[:, :, 1], qkv[:, :, 2], lk, lv, max_samples=4096, seed=0)
    return m


def fit_basis(m: PAALookupFusion, val_emb, seed=0):
    """k-means 初始化 basis（每个 group 用对应 head 的 k 与 v 混合）。"""
    g = torch.Generator().manual_seed(seed)
    B, T = 8, 512
    dists = torch.randint(1, 300, (B,), generator=g).tolist()
    vals = torch.randint(0, NV, (B,), generator=g).tolist()
    x, _, _ = make_batch(B, T, dists, vals, val_emb, seed=seed + 1)
    with torch.no_grad():
        qkv = m.qkv(x).view(B, T, 3, H, DH)
        k, v = qkv[:, :, 1], qkv[:, :, 2]
        for gi in range(m.cfg.groups):
            hs = [h for h in range(H) if h % m.cfg.groups == gi]
            if not hs:
                continue
            X = torch.cat([t[:, :, hs].reshape(-1, DH) for t in (k, v)]).float()
            cents = AttnEngramPQ._kmeans(X, m.cfg.basis_slots, iters=20, seed=seed + gi)
            m.basis[gi].copy_(cents.to(m.basis.dtype))
    return m


# ---------------------------------------------------------------- 主流程
def build_variants(quick=False):
    variants = {}
    variants['full'] = wire(PlainAttn(window=None))
    variants['window'] = wire(PlainAttn(window=W))
    m = PAALookupFusion(PAATableConfig(d_model=D, n_heads=H, window=W, basis_slots=64,
                                       top_k=2, groups=2, fallback_threshold=1e9,
                                       use_rel_pos=False))
    variants['paa'] = wire(m)
    for name, G, C in (('pq_g8c256', 8, 256), ('pq_g8c16', 8, 16),
                       ('pq_g4c64', 4, 64), ('pq_g2c256', 2, 256)):
        m = AttnEngramPQ(PAAPQConfig(d_model=D, n_heads=H, window=W, pq_subspaces=G,
                                     pq_codes=C, pq_stages=1, fallback_threshold=1e9,
                                     use_rel_pos=False))
        variants[name] = wire(m)
    m = AttnEngramLUT(PAALUTConfig(d_model=D, n_heads=H, window=W, ngram=2,
                                   table_rows=8192, n_hash=1, vocab_bound=256,
                                   use_rel_pos=False))
    variants['lut'] = wire(m)
    for name, kw in (
        ('hyb_resadd', dict(code_mode='residual', mix_mode='residual_add',
                            pq_subspaces=8, pq_codes=256)),
        ('hyb_resadd_g4c64', dict(code_mode='residual', mix_mode='residual_add',
                                  pq_subspaces=4, pq_codes=64)),
        ('hyb_kvgate', dict(code_mode='absolute', mix_mode='kv_gate',
                            pq_subspaces=8, pq_codes=256)),
        ('hyb_attnresid', dict(code_mode='absolute', mix_mode='attn_resid',
                               pq_subspaces=8, pq_codes=256)),
        ('hyb_resattn', dict(code_mode='residual', mix_mode='attn_resid',
                             pq_subspaces=8, pq_codes=256)),
    ):
        m = AttnEngramHybrid(PAAHybridConfig(d_model=D, n_heads=H, window=W, ngram=2,
                                             table_rows=8192, n_hash=1, vocab_bound=256,
                                             use_rel_pos=False, fallback_threshold=1e9,
                                             **kw))
        variants[name] = wire(m)
    return variants


def run_accuracy(variants, val_emb, lengths, dists_by_T, reps):
    res = {}
    static_list = [(n + '_static', m) for n, m in variants.items()
                   if isinstance(m, (AttnEngramLUT, AttnEngramHybrid))]
    names = list(variants.keys()) + [n for n, _ in static_list]
    for T in lengths:
        dists = [d for d in dists_by_T[T] if d < T - 1]
        B = len(dists)
        acc = {n: [] for n in names}
        cos = {n: [] for n in names}
        for r in range(reps):
            vals = [int(v) for v in torch.randint(0, NV, (B,), generator=torch.Generator().manual_seed(1000 + r))]
            x, ids, pos = make_batch(B, T, dists, vals, val_emb, seed=2000 + r)
            target = torch.tensor(vals)
            # ---- Task A：动态 KV（LUT 表保持随机，不写入） ----
            for n, m in variants.items():
                pred, c = score(m, x, ids, vals, val_emb)
                acc[n].append((pred == target).float())
                cos[n].append(c)
            # ---- Task B：静态表（写入 needle 行；逐条 B=1 避免跨样本地址冲突） ----
            for sname, m in static_list:
                pa, pc = [], []
                for bi in range(B):
                    with torch.no_grad():
                        backup = [[t.clone() for t in m.tables_k],
                                  [t.clone() for t in m.tables_v]]
                    fill_lut_table(m, ids[bi:bi + 1], pos[bi:bi + 1],
                                   vals[bi:bi + 1], val_emb)
                    pred, c = score(m, x[bi:bi + 1], ids[bi:bi + 1],
                                    vals[bi:bi + 1], val_emb)
                    pa.append((pred == target[bi:bi + 1]).float())
                    pc.append(c)
                    with torch.no_grad():
                        for i in range(len(m.tables_k)):
                            m.tables_k[i].copy_(backup[0][i])
                            m.tables_v[i].copy_(backup[1][i])
                acc[sname].append(torch.cat(pa))
                cos[sname].append(torch.cat(pc))
        out = {}
        for n in names:
            a = torch.stack(acc[n])          # (reps, B)
            c = torch.stack(cos[n])
            per_dist = a.mean(0)             # (B,)
            cos_dist = c.mean(0)
            out[n] = {
                'acc': round(float(a.mean()), 4),
                'cos': round(float(c.mean()), 4),
                'by_dist': {str(d): round(float(per_dist[i]), 4) for i, d in enumerate(dists)},
                'cos_by_dist': {str(d): round(float(cos_dist[i]), 4) for i, d in enumerate(dists)},
            }
        res[str(T)] = {'dists': dists, 'variants': out}
        print(f'[acc] T={T} done', flush=True)
    return res


def run_latency(variants, lengths, reps=3):
    res = {}
    for T in lengths:
        x = torch.randn(1, T, D)
        ids = torch.randint(0, 64, (1, T))
        for n, m in variants.items():
            m.eval()
            with torch.no_grad():
                for _ in range(2):                          # warmup
                    _ = fwd(m, x, ids)
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    _ = fwd(m, x, ids)
                    ts.append(time.perf_counter() - t0)
            res.setdefault(n, {})[str(T)] = round(float(min(ts)) * 1000, 1)
        print(f'[lat] T={T} done', flush=True)
    return res


def state_bytes_table(T=32768):
    exact = 2 * D * 4 * T                                   # 精确 KV（fp32）
    win_fixed = 2 * H * (W - 1) * DH * 4
    rows = []
    rows.append(('full', exact, 2 * D * 4))
    rows.append(('window', win_fixed + 2 * H * DH * 4, 0.0))
    paar = PAALookupFusion(PAATableConfig(d_model=D, n_heads=H, window=W, basis_slots=64,
                                          top_k=2, groups=2, use_rel_pos=False))
    paa_per_head = 2 * 2 * (2 + 4) + 1                      # 25 B/head（K=2）
    rows.append(('paa', win_fixed + (T - W) * H * paa_per_head, H * paa_per_head))
    for name, G, C in (('pq_g8c256', 8, 256), ('pq_g8c16', 8, 16),
                       ('pq_g4c64', 4, 64), ('pq_g2c256', 2, 256)):
        d = pq_state_bytes_total(T, H=H, dh=DH, W=W, subspaces=G, stages=1)
        rows.append((name, d['total'], d['per_token']))
    d = lut_state_bytes_total(T, H=H, dh=DH, W=W, n_hash=1)
    rows.append(('lut', d['total'], d['per_token']))
    rows.append(('lut(addr=0)', d['window_bytes'], 0))
    for name, G in (('hyb_resadd', 8), ('hyb_resadd_g4c64', 4),
                    ('hyb_kvgate', 8), ('hyb_attnresid', 8), ('hyb_resattn', 8)):
        d = hybrid_state_bytes_total(T, H=H, dh=DH, W=W, subspaces=G, stages=1,
                                     n_hash=1, addr_bytes=4)
        rows.append((name, d['total'], d['per_token']))
    return [{'variant': n, 'bytes_total_T': int(t), 'bytes_per_token': int(pt)} for n, t, pt in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'paa_rkm_20270101'))
    ap.add_argument('--name', default='long_retrieval')
    ap.add_argument('--no-latency', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    torch.manual_seed(0)

    val_emb = make_value_table(0)
    variants = build_variants(a.quick)

    # 拟合 PQ 码本 / PAA basis（逐个，避免重复开销）
    for n, m in variants.items():
        if isinstance(m, AttnEngramPQ) or n.startswith('pq_'):
            fit_pq(m, val_emb)
        elif n == 'paa':
            fit_basis(m, val_emb)
        elif isinstance(m, AttnEngramHybrid):
            fit_hybrid(m, val_emb)
    for m in variants.values():
        m.eval()

    if a.quick:
        lengths = [512, 1024]
        dists_by_T = {512: [8, 40, 200, 420], 1024: [8, 40, 200, 600, 900]}
        reps = 1
        lat_T = [512, 1024]
        lat_reps = 1
    else:
        lengths = [512, 1024, 2048]
        dists_by_T = {
            512: [8, 32, 48, 96, 256, 448],
            1024: [8, 32, 64, 128, 384, 768, 960],
            2048: [8, 32, 64, 128, 384, 768, 1536, 1980],
        }
        reps = 3
        lat_T = [512, 1024, 2048, 4096]
        lat_reps = 7

    acc = run_accuracy(variants, val_emb, lengths, dists_by_T, reps)
    lat = {} if a.no_latency else run_latency(variants, lat_T, lat_reps)
    sb = state_bytes_table(32768)

    result = {'config': {'d_model': D, 'n_heads': H, 'window': W, 'V': NV,
                         'S': S, 'T_bytes_table': 32768},
              'accuracy': acc, 'latency_ms': lat, 'state_bytes': sb}

    # 汇总打印
    names = sorted({n for t in acc.values() for n in t['variants']})
    for T in acc:
        print(f'\n=== 检索准确率 T={T} (距离 D: {acc[T]["dists"]}) ===')
        print(f'{"variant":12s} ' + ' '.join(f'D={d:<5d}' for d in acc[T]['dists']) + '  acc    cos')
        print('  (单元格为距 query 距离 D 处的余弦相似度)')
        for n in names:
            v = acc[T]['variants'][n]
            cells = ' '.join(f'{v["cos_by_dist"][str(d)]:.3f}  ' for d in acc[T]['dists'])
            print(f'{n:12s} {cells} {v["acc"]:.3f}  {v["cos"]:.3f}')
    if lat:
        print('\n=== forward 延迟 (ms, B=1, CPU) ===')
        Ts = sorted({int(t) for v in lat.values() for t in v})
        print(f'{"variant":12s} ' + ' '.join(f'T={t:<6d}' for t in Ts))
        for n in [x for x in names if x in lat]:
            print(f'{n:12s} ' + ' '.join(f'{lat[n].get(str(t), float("nan")):<8.1f}' for t in Ts))
    print('\n=== 运行态字节 (T=32768, B=1, 单层, K/V 合算) ===')
    for r in sb:
        print(f'{r["variant"]:12s} total={r["bytes_total_T"]:>10,d} B  per_token={r["bytes_per_token"]:>5,d} B')

    path = os.path.join(a.out, a.name + '.json')
    json.dump(result, open(path, 'w'), indent=2)
    print('\nsaved', path)


if __name__ == '__main__':
    main()
