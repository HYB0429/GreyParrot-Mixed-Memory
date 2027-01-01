# -*- coding: utf-8 -*-
"""AttnEngram-PQ 编码效率基准（合成数据，CPU 可跑）。

在合成的结构化 KV 激活（混合高斯）上对比：
  * 原版 AttnEngram 编码风格：basis 槽位 + top-k softmax 权重（每向量 12 B）
  * AttnEngram-PQ：乘积量化，k-means 拟合码本（每向量 8 B；残差 2 阶段 16 B）

只用于展示编码器趋势与回归测试；真实模型上的数字见 docs/QWEN35_PAA_0_8B.md。

运行：python research/paa_rkm/paa_pq_bench.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from greyparrot.paa_pq import AttnEngramPQ, PAAPQConfig, pq_bytes_per_token_head


def make_data(N=2048, dh=128, n_centers=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_centers, dh, generator=g)
    centers = centers / centers.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    labels = torch.randint(0, n_centers, (N,), generator=g)
    X = centers[labels] + 0.25 * torch.randn(N, dh, generator=g)
    # 每个向量随机缩放，模拟 attention 激活的尺度差异
    X = X * (0.5 + torch.rand(N, 1, generator=g))
    return X


def rel_l2(X, rec):
    return ((X - rec).pow(2).sum(-1).sqrt()
            / X.pow(2).sum(-1).sqrt().clamp_min(1e-8)).mean().item()


def softmax_basis_codec(X, slots=64, top_k=2, train_steps=200, seed=0):
    """原版 AttnEngram 编码：basis + top-k softmax 重建（idx int16 + 权重 fp32）。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g)[:slots]
    basis = torch.nn.Parameter(X[perm].clone())
    opt = torch.optim.Adam([basis], lr=2e-2)
    for _ in range(train_steps):
        sc = X @ basis.T
        tv, ti = sc.topk(top_k, dim=-1)
        w = torch.softmax(tv, dim=-1)
        rec = (basis[ti] * w.unsqueeze(-1)).sum(1)
        loss = (X - rec).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        sc = X @ basis.T
        tv, ti = sc.topk(top_k, dim=-1)
        w = torch.softmax(tv, dim=-1)
        rec = (basis[ti] * w.unsqueeze(-1)).sum(1)
    bytes_per_vec = top_k * (2 + 4)     # int16 idx + fp32 weight
    return rel_l2(X, rec), bytes_per_vec


def pq_codec(X, H, G, C, stages, iters=15, seed=0):
    dh = X.shape[1]
    assert dh % H == 0 and (dh // H) % G == 0
    cfg = PAAPQConfig(d_model=dh, n_heads=H, window=4, pq_subspaces=G,
                      pq_codes=C, pq_stages=stages, fallback_threshold=1e9)
    m = AttnEngramPQ(cfg)
    xu = X.view(1, -1, H, dh // H)                      # (1,N,H,dh')
    t0 = time.time()
    m.fit_codebook(xu, xu, iters=iters, max_samples=min(X.shape[0], 2048), seed=seed)
    t_fit = time.time() - t0
    with torch.no_grad():
        idx, rec, err = m._quantize(xu, m.k_codebook)
        idx2, rec2, _ = m._quantize(xu, m.v_codebook)
        rec = rec[:, :, 0, :]
        rec2 = rec2[:, :, 0, :]
        r = rel_l2(X, rec.reshape(-1, dh))
        r2 = rel_l2(X, rec2.reshape(-1, dh))
    bytes_per_vec = stages * G                    # K 或 V 单边，每向量
    return 0.5 * (r + r2), bytes_per_vec, t_fit


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    X = make_data()
    print(f'data: N={X.shape[0]} dh={X.shape[1]}')
    rows = []
    err, b = softmax_basis_codec(X)
    rows.append(('baseline basis64 top2 softmax (trained)', b, err))
    print(f'{"method":44s} {"B/vec":>6s} {"rel-L2":>8s}')
    for name, b, err in rows:
        print(f'{name:44s} {b:6d} {err:8.4f}')

    for stages in (1, 2):
        err, b, tf = pq_codec(X, H=1, G=8, C=256, stages=stages)
        print(f'{"PQ 8x256 stages=%d (kmeans fit)" % stages:44s} {b:6d} {err:8.4f}   (fit {tf:.2f}s)')
    # 随机码本（未 fit）对照
    m = AttnEngramPQ(PAAPQConfig(d_model=128, n_heads=1, window=4, pq_subspaces=8,
                                 pq_codes=256, fallback_threshold=1e9))
    with torch.no_grad():
        _, rec, _ = m._quantize(X.view(1, -1, 1, 128), m.k_codebook)
        print(f'{"PQ 8x256 stages=1 (random codebook)":44s} {8:6d} {rel_l2(X, rec[0, :, 0]):8.4f}')
    # 字节账参考
    print('\nNote: baseline basis64 top2 softmax 每 token·head(K+V 合算) = 2*12+3 = 27 B;'
          f' PQ 8x256 s1 = {pq_bytes_per_token_head(1, 8)} B, s2 = {pq_bytes_per_token_head(2, 8)} B.')


if __name__ == '__main__':
    main()
