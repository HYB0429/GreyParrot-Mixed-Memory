# AttnEngram-PQ：乘积量化码本的 AttnEngram（PAA 核心组件改进）

> 代码：`greyparrot/paa_pq.py`（`AttnEngramPQ` / `PAAPQConfig`）
> 测试：`tests/paa_rkm/test_paa_pq.py`　基准：`research/paa_rkm/paa_pq_bench.py`

## 1. 为什么改编码器

原版 AttnEngram（`greyparrot/paa.py`）对离开窗口的 token 的 K/V 做 top-k 软量化：

```
sc  = k · basis[g]              # 按 head 分组共享一块 basis
idx = topk(sc, k)               # K 个槽位指针（int16）
w   = softmax(sc[idx])          # K 个 fp32 权重
K̂  = Σ_j w_j · basis[idx_j]
```

每 token·每 head（K/V 合算，K=2）存 `2·K·(2+4) + 1 + 2 = 27 B`。
Qwen3.5-0.8B 的联合训练诊断（`docs/QWEN35_PAA_0_8B.md`）给出两个瓶颈：

- K/V 重建相对误差 0.74–0.87，槽位熵 3.5–3.8（上限 ln 64 = 4.16），容量已经接近饱和；
- 同一批激活上的编码方案对比：**PQ 8×256 用 8 B/向量就达到与原版 24 B 相当甚至更低的误差**；
  256 槽 + top-4 的 k-means 码本也比原版好，但字节数更高。

因此把编码器换成 **乘积量化（Product Quantisation, PQ）**，并可叠加残差阶段。

## 2. 编码 / 解码

设 token 的 K/V 向量 `x ∈ R^dh`，切成 `G` 个子空间 `x_g ∈ R^(dh/G)`，每个子空间一张码本
`C_g ∈ R^(codes × dh/G)`（K、V 各一套，可按 head 独立）：

```
编码：  idx_g = argmin_c ‖x_g − C_g[c]‖²          (硬最近邻，索引 1 B)
        x̂_g  = C_g[idx_g]
        err  = mean_dh( (x − x̂)² )
残差：  R ← x − Σ_{s'<s} x̂^{(s')}，对 R 继续量化（stages > 1）
解码：  x̂ = Σ_s concat_g C_g^{(s)}[idx_g^{(s)}]
```

- **无浮点权重**：每个子空间只存 1 B 索引（`codes ≤ 256` 用 uint8，否则 int16）。
- **码本可学习**：`k_codebook` / `v_codebook` 是 `nn.Parameter`，端到端梯度经 `gather` 流入；
  亦可先 `m.fit_codebook(k, v)` 用 k-means 把码本对齐到当前激活分布（强烈建议）。
- **exact 回退保留**：`err_K + err_V > fallback_threshold` 时，该 token 回退到稀疏池里的原始 K/V，
  语义与原版一致（阈值=0 时退化为精确 attention，测试已验证逐项等价）。

## 3. 字节账（每 token·每 head，K/V 合算）

| 方案 | 码 | flag | eidx | 合计 | 相对原版 |
|---|---|---|---|---|---|
| 原版 AttnEngram（K=2，int16+fp32） | 24 B | 1 B | 2 B | **27 B** | — |
| **PQ G=8, stages=1, 256 码** | 16 B | 1 B | 2 B | **19 B** | −30% |
| **PQ G=8, stages=2, 256 码** | 32 B | 1 B | 2 B | **35 B** | +30%（换更低误差） |
| **PQ G=4, stages=1, 256 码** | 8 B | 1 B | 2 B | **11 B** | −59% |

`pq_bytes_per_token_head(stages, subspaces, exact, dh)` / `pq_state_bytes_total(...)` 给出公式；
`AttnEngramPQ.state_logical_bytes(state)` 与物理 state 张量字节数测试对齐。

## 4. 用法

```python
from greyparrot.paa_pq import AttnEngramPQ, PAAPQConfig

cfg = PAAPQConfig(d_model=1024, n_heads=8, window=64,
                  pq_subspaces=8, pq_codes=256, pq_stages=1,
                  fallback_threshold=0.5, recon_weight=1.0)
m = AttnEngramPQ(cfg)

m.fit_codebook(k_sample, v_sample)      # 可选：用采样的 K/V 做 k-means 初始化码本
out = m(x)                              # 训练 / prefill（返回 (B,T,d)）
out, state = m(x, return_state=True)    # 带压缩缓存状态（只有 int 码，无稠密 KV）
out_t, state = m.step(x[:, t], state, position=t)   # 单 token 流式解码
loss = out.pow(2).mean() + m.last_aux_loss          # last_aux_loss = recon_weight * mean(err)
```

接入部分层替换模型（`greyparrot/qwen35_replace.py`、`greyparrot/llama32_replace.py`）：

| spec | 含义 |
|---|---|
| `paa1pq` | 最后一层 full-attention 换成 AttnEngram-PQ |
| `paa3pq` | Qwen3.5 的 15/19/23 三层换成 AttnEngram-PQ |
| `rkmpq` | 最后两层 linear→RKMv2，最后一层 full→AttnEngram-PQ |

`PAA_PQ_KW` 给出 Qwen3.5-0.8B（head_dim=128）与 Llama-3.2-1B（head_dim=256）的默认配置；
`state_bytes_analytic('paa1pq', T)` 已计入 PQ 的每 head 19 B。

## 5. 本地验证

`tests/paa_rkm/test_paa_pq.py`（CPU，全部通过）：

| 检查 | 结果 |
|---|---|
| `_quantize` 与 `_dequantize` 互逆 | max diff < 1e-6 |
| 因果性（改未来不影响过去） | max diff < 1e-6 |
| 整段 forward 与逐 token step 等价（阈值 ∞ / 0 / 0.15） | max diff < 3e-5 |
| 阈值=0 全 exact 与精确 attention 参考一致 | max diff < 2e-5 |
| k-means 拟合降低重建误差 | 0.527 → 0.134（1 阶段）→ 0.012（2 阶段） |
| 梯度能到达 qkv / out / 两张码本 | 全部非零有限 |
| 字节账：公式 == 逻辑 == 物理 state 字节 | 一致（4×1 → 11 B/head） |

合成数据上的编码效率（`research/paa_rkm/paa_pq_bench.py`，N=2048, dh=128，64 簇混合高斯）：

| 方法 | B/向量 | 相对 L2 |
|---|---|---|
| 原版风格 basis64 + top-2 softmax（训练 200 步） | 12 | 0.9299 |
| **PQ 8×256, stages=1（k-means 拟合）** | **8** | **0.6972** |
| **PQ 8×256, stages=2（k-means 拟合）** | **16** | **0.4784** |
| PQ 8×256, stages=1（随机码本，未拟合） | 8 | 0.8570 |

即：**用更少字节达到更低重建误差**；拟合前后差距说明 k-means 初始化对硬码本很关键。
合成数据只用于趋势/回归，真实模型 CE 与检索质量需要在 GPU 上用同一训练协议复测
（本轮本地环境无 GPU 且远程 AutoDL 实例 SSH 不可达，尚未跑）。

## 6. 后续

- 真实模型 CE / needle 对比：`paa1pq` / `paa3pq` 与 `paa1` / `paa3` 同协议训练，对比 gap 与字节账；
- 共享表的 PQ 版本（`SharedPAAProducer` 的 reader 通路）与按 head 自适应码本大小；
- RoPE 前编码 / 按层分配子空间数（L23 的 V 误差天然低）。
