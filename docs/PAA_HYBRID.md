# AttnEngram-Hybrid：LUT × PQ 结合 + 注意力残差门控

`greyparrot/paa_hybrid.py` · `AttnEngramHybrid` / `PAAHybridConfig`

把两种记忆通道放进同一个模块：

- **attnengram-LUT**（`paa_lut.py`）：哈希地址 `a_j = hash(后缀 n-gram) mod M` 直接查可学习 KV 表——**静态先验**，历史状态 0 B 码、无重建误差，但表里没有的 KV 就查不到；
- **attnengram-PQ**（`paa_pq.py`）：逐 token 乘积量化码（19 B/head/token）——**动态压缩**，能编码任意 in-context KV，但码率有限时存在重建误差。

Hybrid 让 LUT 当粗先验/免费码本，PQ 只编码它补不上的部分，并用门控决定两条通道的混合比例。

---

## 1. 两种编码 × 三种混合

### 码级（`code_mode`）

| | 公式（窗口外历史 token j） | 说明 |
|---|---|---|
| `absolute` | `K̂_j = PQ_k(k_j)`, `V̂_j = PQ_v(v_j)` | PQ 独立编码（与纯 PQ 相同） |
| `residual` | `K̂_j = E_K[a_j] + PQ_k(k_j − E_K[a_j])`, `V̂_j = E_V[a_j] + PQ_v(v_j − E_V[a_j])` | LUT 行作粗码本，PQ 只编码相对先验的残差 |

### 混合（`mix_mode`）

1. **`residual_add`**（要求 `code_mode="residual"`）：直接使用残差码重建值，等价于 KV 相加：
   `K = LUT + PQ(k − LUT)`。无额外门控参数。

2. **`kv_gate`**（要求 `code_mode="absolute"`）：逐 head、逐通道可学习门控 `λ = σ(gate_logit) ∈ (0,1)^{H×2×dh}`，在 KV 空间插值：

   ```
   K̃_j = K̂_j^PQ + λ_k ⊙ (E_K[a_j] − K̂_j^PQ)
   Ṽ_j = V̂_j^PQ + λ_v ⊙ (E_V[a_j] − V̂_j^PQ)
   ```

3. **`attn_resid`**（`absolute` 或 `residual` 皆可）：**双分支读出 + 注意力残差门控**：

   ```
   动态分支：窗口精确 KV + 动态历史（残差码时还含 LUT 基底）  → y_dyn
   静态分支：窗口精确 KV + LUT 查表历史                        → y_stat
   g_t = σ( w_q·q̂_t + w_y·ŷ_dyn_t + b_h )          # 逐 token、逐 head
   y_t = y_dyn + g_t ⊙ (y_stat − y_dyn)            # 注意力输出残差混合
   ```

   `g=0` 严格退化为纯动态分支，`g=1` 严格退化为纯静态分支；门控以 query 与**动态分支的注意力输出**（即「注意力残差」通道）为条件。这是三种里唯一逐 token 自适应、也是唯一做两次 softmax 的。

窗口内仍是精确 KV（带相对位置偏置），exact 回退语义与 PQ/LUT 一致（`err_K+err_V > τ` 时历史槽存原始 k/v 到稀疏池）。

---

## 2. 字节账

每 token（K/V 合算）：

```
PQ 码   H · (2·stages·G + 3) B      # K、V 各 S 字节索引 + 1 B exact 标志 + 2 B eidx
地址    n_hash · 4 B                # 查表地址（可从 token ids 重算 → 0）
窗口    2·H·(W−1)·dh·4 B（固定）
```

| 配置（H=2, dh=64, G=8, stages=1, W=64） | 历史 KV/token | T=32768 单层总状态 |
|---|---|---|
| 精确 KV | 1024 B | 33.55 MB |
| PQ 8×256 | 38 B | 1.31 MB |
| **Hybrid（任意 mix）** | **42 B**（= 38 + 4） | **1.44 MB** |
| Hybrid 4×64 | 26 B（= 22 + 4） | 0.92 MB |
| LUT | 4 B（或 0） | 0.20 MB |

`hybrid_state_bytes_total()` 给出解析账；`hybrid_bytes_per_token_head(stages, subspaces) = 2·stages·subspaces + 3`。

---

## 3. 用法

```python
from greyparrot.paa_hybrid import AttnEngramHybrid, PAAHybridConfig

cfg = PAAHybridConfig(
    d_model=1024, n_heads=8, window=64,
    ngram=2, table_rows=65536,           # LUT
    pq_subspaces=8, pq_codes=256,        # PQ
    code_mode="residual", mix_mode="attn_resid",   # 或 "residual_add" / "kv_gate"
    gate_bias=0.0,                       # attn_resid 门控初值（σ(0)=0.5）
    fallback_threshold=0.5, recon_weight=1.0,
)
m = AttnEngramHybrid(cfg)

# 可选：k-means 初始化 PQ 码本（residual 模式须传查表值）
addr = m.address(ids)
lk, lv = m.lookup_k(addr), m.lookup_v(addr)
m.fit_codebook(k, v, lk, lv)

out = m(x, ids)                                   # 整段 forward
out, st = m(x, ids, return_state=True)            # 取得流式状态
out_t, st = m.step(x[:, t], ids[:, t], st, position=t)   # 单 token step
```

| 字段 | 取值 | 说明 |
|---|---|---|
| `code_mode` | `absolute` / `residual` | PQ 编绝对值 / 编码相对查表的残差 |
| `mix_mode` | `residual_add` / `kv_gate` / `attn_resid` | 见 §1（前两者对 `code_mode` 有约束） |
| `gate_bias` | float，默认 0.0 | `attn_resid` 门控 bias 初值（0 → g=0.5；负值更偏动态分支） |
| `fallback_threshold` | 默认 0.5 | 残差码时按 PQ 重建误差判断回退 |
| `internal_norm` | 默认 True | 历史 K 做 L2 归一化后算 logits |

---

## 4. 测试（`tests/paa_rkm/test_paa_hybrid.py`，9 项全通过，CPU）

| 测试 | 断言 |
|---|---|
| smoke | 4 种 (code × mix) 组合前向形状、辅助损失有限、参数账自洽 |
| causal | 改未来 x / 未来 ids 不影响过去输出（< 1e-6） |
| forward == step | 4 组合 × 3 阈值（1e9 / 0 / 0.15）+ ngram∈{1,3}、n_hash=2；prefill 切 2/4/9 与从头逐步，最大误差 < 3e-5（实测 ~2e-7） |
| exact 参考 | threshold=0 全回退时与「窗口精确 + 历史 normed-k」参考注意力一致（< 2e-5） |
| 退化极限 | `residual_add`+零码本 == `AttnEngramLUT`；`kv_gate` λ→1 == LUT、λ→0 == `AttnEngramPQ`；`attn_resid` g→1 == LUT、g→0 == PQ（均 < 2e-5） |
| 残差码本拟合 | `fit_codebook(k, v, lk, lv)` 使残差重建误差 0.362 → 0.200 |
| 梯度 | qkv / out / 两个码本 / LUT 表 / 门控（`kv_gate_logit` 或 `gate_w_q, gate_w_y, gate_b`）均有非零有限梯度 |
| 门控条件 | `attn_resid` 改变 `gate_w_q`/`gate_w_y` 会改变输出（门控确实依赖 query 与动态分支输出） |
| 字节账 | 码张量物理字节 == `n·B·H·(2S+3)`；解析账 19 B/head、+4 B/token 地址 |

---

## 5. 长程检索探针（合成 KV，CPU，无训练）

协议同 [LONG_RETRIEVAL.md](LONG_RETRIEVAL.md)：长度 T，末尾 query，距离 D 处埋 needle（key→value），W=64，value 从 256 个随机单位向量中 argmax 读出。Hybrid 的 PQ 码本用 k-means 拟合（`fit_codebook`），LUT 表保持随机（**未训练**）。

- **动态任务**：只给序列本身，LUT 表未写入 needle（考察 in-context 记忆）；
- **静态任务**（后缀 `_static`）：把 needle 所在地址的表行写成精确 `(K=e1, V=value)`（考察表命中时的融合收益）。

结果文件：`results/paa_rkm_20270101/long_retrieval_hybrid.json`（完整版，T=512/1024/2048；延迟为 7 次取最小）。
复现：`python3 research/paa_rkm/bench_long_retrieval.py --name long_retrieval_hybrid`（约 1 分 50 秒）。

### 5.1 T=2048 时窗口外（D ≥ 64）的余弦相似度 / top-1

| 方法 | D=64 | D=128 | D=384 | D=768 | D=1536 | D=1980 | top-1 |
|---|---|---|---|---|---|---|---|
| full（上界） | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| window | 0.05 | −0.12 | −0.02 | −0.03 | −0.05 | −0.04 | 0.25 |
| paa（basis） | 0.19 | 0.18 | 0.18 | 0.20 | 0.25 | 0.13 | 0.25 |
| lut（动态，表随机） | 0.00 | −0.07 | 0.00 | −0.04 | −0.01 | 0.03 | 0.25 |
| **lut_static** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pq_g8c256 | 0.83 | 0.82 | 0.80 | 0.81 | 0.81 | 0.81 | 1.00 |
| pq_g4c64 | 0.57 | 0.57 | 0.56 | 0.57 | 0.56 | 0.58 | 1.00 |
| **hyb_resadd**（8×256） | 0.64 | 0.66 | 0.68 | 0.65 | 0.75 | 0.66 | 1.00 |
| hyb_resadd_static | 0.90 | 0.92 | 0.90 | 0.92 | 0.91 | 0.92 | 1.00 |
| **hyb_resadd_g4c64** | 0.09 | 0.30 | −0.04 | −0.06 | 0.21 | 0.23 | 0.29 |
| hyb_resadd_g4c64_static | 0.78 | 0.80 | 0.83 | 0.80 | 0.80 | 0.77 | 1.00 |
| **hyb_kvgate**（λ=0.5） | 0.46 | 0.56 | 0.50 | 0.55 | 0.57 | 0.61 | 1.00 |
| hyb_kvgate_static | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 1.00 |
| **hyb_attnresid**（g=0.5） | 0.82 | 0.81 | 0.79 | 0.81 | 0.80 | 0.81 | 1.00 |
| hyb_attnresid_static | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 1.00 |
| **hyb_resattn** | 0.73 | 0.65 | 0.65 | 0.61 | 0.70 | 0.66 | 1.00 |
| hyb_resattn_static | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 1.00 |

（T=512/1024 趋势一致，D < W 时所有方法都等于 full。）

### 5.2 forward 延迟（ms，B=1，CPU 7 次取最小）与状态字节

| 方法 | T=512 | T=1024 | T=2048 | T=4096 | 字节/token | T=32768 总状态 |
|---|---|---|---|---|---|---|
| full | 1.3 | 3.0 | 18.8 | 95.3 | 1024 | 33.55 MB |
| lut | 2.6 | 6.5 | 45.7 | 213.3 | 4 | 0.20 MB |
| paa | 3.8 | 8.2 | 46.2 | 219.3 | 50 | 1.70 MB |
| pq_g8c256 | 5.9 | 30.3 | 99.4 | 310.7 | 38 | 1.31 MB |
| pq_g4c64 | 3.9 | 9.0 | 86.0 | 211.9 | 22 | 0.79 MB |
| hyb_resadd | 6.3 | 31.1 | 101.7 | 319.6 | 42 | 1.44 MB |
| hyb_resadd_g4c64 | 4.0 | 9.3 | 52.1 | 235.1 | 26 | 0.92 MB |
| hyb_kvgate | 6.1 | 30.5 | 102.4 | 326.1 | 42 | 1.44 MB |
| hyb_attnresid | 7.8 | 35.4 | 145.6 | 526.8 | 42 | 1.44 MB |
| hyb_resattn | 8.0 | 36.6 | 147.1 | 530.7 | 42 | 1.44 MB |

---

## 6. 结论（哪些成立、哪些有代价）

1. **输出侧注意力残差门控（`attn_resid`）是三种混合里最稳的**：
   - 动态任务余弦 0.81（D=1980）与纯 PQ 完全持平——因为混合发生在 softmax 之后，静态分支在表未命中时输出接近零向量（随机表让注意力分散），加 `0.5·(y_stat−y_dyn)` 不改变方向；
   - 静态任务余弦从纯 PQ 的 0.81 提到 0.96（同字节 +4 B/token）；
   - 代价：两次 softmax → T=4096 延迟 527 ms，是纯 PQ 的 1.7×（`residual_add` / `kv_gate` 只多 ~3–5%）。

2. **KV 空间插值（`kv_gate`）在门控未决（λ=0.5）时伤动态检索**：历史键被插值后 needle 的 logit 边际被砍半，余弦 0.81 → 0.61（top-1 靠探针本身对比度还保得住，真实模型会更敏感）。**结论：要混合两条记忆，混读出（输出侧）比混键（KV 空间）安全。** `kv_gate` 的 λ 必须靠训练学到 0/1 附近才有意义。

3. **残差码（`residual_add`）的收益完全取决于先验质量**：
   - 表命中（静态任务）：同码率下全面优于纯 PQ——8×256：0.92 vs 0.83；**4×64：0.77 vs 0.58，低码率下收益最大**（11 B/head 的码就有接近 22 B 的保真度）；
   - 表随机/错配（动态任务）：残差 = `k − 随机表行` 方差翻倍，同码率重建误差变大——8×256：0.66 vs 0.83；4×64：0.23 vs 0.58，低码率直接崩。**「LUT 当粗码本」在低码率下是先验准赚大、先验错亏大。**
   - 端到端训练时表会收敛到 n-gram 条件均值（真实 LM 的 K/V 与 token id 强相关），残差方差 < 原方差，理论上同码率两头都赚；但合成探针里 filler 的 KV 与 id 独立，**测不出训练后的收益，需真实模型验证**。

4. **`resattn`（残差码 + 注意力残差门控）**：静态任务余弦 0.97（hybrid 里最高），动态任务被残差先验惩罚到 0.66。定位：表可信度高时用；表可靠性未知时用 `attnresid`（绝对码）更安全。

5. **门控的当前局限（诚实记录）**：`attn_resid` 的门控只以 `q` 与 `y_dyn` 为条件，**看不到静态分支是否可信**——探针中动态/静态任务其实无法仅凭这两个输入区分，所以未训练门控只能停在 g=0.5（静态收益 0.96、动态不损）。改进方向：把静态分支的置信度（注意力熵 / 最大权重）或每个表行的可靠性统计（命中频次）也作为门控输入，并在真实 CE 上学习。

6. **验收状态**：模块实现、9 项 CPU 测试、探针全部通过；与替换层（`qwen35_replace.py` 的 `paapq` 等 spec）尚未接入——Hybrid 需要 `input_ids`，要仿照 `paa_lut` 透传接口，留待 GPU 模型实验时一起做。

## 7. 下一步

- GPU / 真实 Qwen3.5-0.8B：`paa1pq` vs `paa1hyb`（`residual_add`/`attn_resid`），表用模型激活训练或 k-means 初始化，对比 CE / NIAH；
- 门控条件加入静态分支置信度（注意力熵、表行使用计数），并做成逐 token 可学；
- 训练时对 LUT 表用 Engram 式大 lr（×5、无 weight decay）分组，让表尽快学到条件均值；
- 用真实激活验证「残差方差 < 原方差」这一关键前提（决定 `residual_add` 是否成立）。
