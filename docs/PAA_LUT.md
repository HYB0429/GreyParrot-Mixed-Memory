# AttnEngram-LUT：查表式 AttnEngram（Engram 思想）

> 代码：`greyparrot/paa_lut.py`（`AttnEngramLUT` / `PAALUTConfig`）；
> 测试：`tests/paa_rkm/test_paa_lut.py`（11 项，CPU 全通过）。

## 1. 思想：Engram 的核心是「查表」，不是「量化」

DeepSeek Engram（arXiv:2601.07372）对记忆的处理方式就一句话：
**把记忆放进表里，用确定性地址 O(1) 直接查**——地址由 token / 后缀 n-gram 哈希给出，
表是可学习参数（容量可线性扩展），读出不做编码、不做重建、不搜索最近邻。

而 AttnEngram（PAA 的 KV 码本）之前的做法恰好相反，是**有损向量量化**：

```
旧：token 离开窗口 → 对它的 k,v 做 top-k / PQ 最近邻量化 → 存指针码 (19–27 B/head)
    → 读出时 K̂ = 码本[idx] 重建（重建误差 0.4–0.8，瓶颈是码本容量）
```

本模块把「窗口外历史 KV」从量化编码换成 **哈希地址查表**：

```
新：窗口外 token j 的地址  a_j = hash(x_{j-n+1},…,x_j) mod M      （只依赖 token id）
    查表得到记忆 KV       K_j = E_K[a_j],  V_j = E_V[a_j]        （E_K, E_V ∈ R^{M×H×dh}）
    读出                  logits: 窗口内 q_t·k_j（精确） ∪ 窗口外 q_t·norm(E_K[a_j])
```

- 地址是**确定性**的：只依赖 token id 序列，可在前向之前算好（`prefetch`，对应
  Engram 的 host-memory 预取）；
- 表是**可学习参数**：训练只更新被访问到的行（稀疏更新，测试验证 6/31 行有梯度）；
- **没有编码器/解码器/重建误差**：表行本身就是要用的 K/V；
- 表行数 `M` 取素数、可线性扩（`table_rows`），对应 Engram 的「参数即记忆」；
- 多头哈希 `n_hash>1`：每头一张互不相同的素数表（Engram 做法），读出取平均降低碰撞。

与仓库里另外两版的对比：

| | 原版 basis top-k | AttnEngram-PQ | **AttnEngram-LUT** |
|---|---|---|---|
| 历史 KV 状态 | 27 B/head/token | 19 B/head/token | **0 B KV 码**；只存地址（4 B/token，可重算 → 0） |
| 误差来源 | 码本容量（重建） | 码本容量（重建） | 无重建误差（表行直接是 KV） |
| 地址 | 学出来的槽位 | 学出来的 PQ 索引 | **确定性 n-gram 哈希**（可预取） |
| 记忆容量 | 码本固定 | 码本固定 | **M 行可线性扩展**（表参数） |
| 记忆性质 | in-context 压缩 | in-context 压缩 | **静态 n-gram 长期记忆** + 窗口内 in-context |

### 字节账（T=4096, H=8, dh=64, W=64, B=1）

| | 窗口 | 历史 | 合计 | 历史每 token |
|---|---|---|---|---|
| AttnEngram-PQ | 262,145 B | 612,864 B（码） | 875,009 B | 152 B |
| **AttnEngram-LUT** | 262,144 B | 16,128 B（地址） | **278,272 B** | **4 B**（重算则 0） |

历史部分的存储下降 **38×**（用 `lut_state_bytes_total` / `pq_state_bytes_total` 可复算）。
代价是表参数：`table_rows=4096, H=8, dh=64` 时每层 4.2M 参数（16.8 MB）；
`table_rows=65536` 时每层 67M 参数（268 MB）——这就是 Engram 的「用参数换状态」。

## 2. 定位要诚实

- 查表 KV 是「n-gram 身份 → 典型 KV」的**静态先验**，它不编码当前序列的具体上下文
  细节（例如某篇文档里出现的那个数字），in-context 细节仍由局部窗口 W 覆盖。
  所以它适合「把词/短语级先验从注意力计算里卸下来」，而不是替代长检索的精确 KV。
- 与 `paa_pq.py` 的关系：两者可以并存（窗口 + 码本 + 表），本模块先做最小可用的
  「窗口 + 查表」；需要混合时把 `AttnEngramLUT` 与 `AttnEngramPQ` 按层/按头混用即可。
- 没有 GPU/权重，**真实 Qwen3.5-0.8B 上的 CE / NIAH 尚未验证**；下一步是接入
  `qwen35_replace.py` 的替换层（需要把 `input_ids` 透传给 token mixer）做同协议对比。

## 3. 用法

```python
import torch
from greyparrot.paa_lut import AttnEngramLUT, PAALUTConfig

cfg = PAALUTConfig(d_model=1024, n_heads=8, window=64,
                   ngram=2, table_rows=65536, n_hash=1,
                   layer_id=2, vocab_bound=129280)
m = AttnEngramLUT(cfg)
out = m(x, input_ids)                                     # 整段 (B,T,d)
out, st = m(x, input_ids, return_state=True)              # 带流式状态
out_t, st = m.step(x[:, t], input_ids[:, t], st, position=t)   # 单 token

# 确定性预取：只用 token id 就能先查好表（host 内存预取接口）
addr, K_mem, V_mem = m.prefetch(input_ids)
```

## 4. 流式状态

`state = {kw, vw（窗口 W−1 个精确 KV）, addr（历史地址序列）, tail（最近 n−1 个 token id）}`：
- 现在每步都要 `q·K_mem[addr_j]`，所以地址序列被缓存（`n_hash × 4 B/token`）；
  如果允许从 `input_ids` 重算，可把 `addr_bytes=0`（`lut_state_bytes_total(..., addr_bytes=0)`）；
- **没有任何历史 K/V 或码字**；`step` 与 `forward` 数值一致（测试 maxdiff < 2e-5）。

## 5. 测试（`python tests/paa_rkm/test_paa_lut.py`）

1. 地址：与朴素乘子-XOR 参考逐项一致、范围 `[0,M)`、素数表互异、层独立、`prefetch`、`address_step`；
2. ngram 语义：n=1 只依赖当前 token，n=2 依赖前一个，地址不看未来；
3. **逐位置手算参考**：窗口内精确 K/V（带 rel bias）+ 窗口外查表 K/V，与模块输出 maxdiff < 2e-5；
4. 窗口外确实读表：改表行 → 窗口内输出不变、窗口外（t≥W）输出变化；
5. 因果性：改未来 hidden / 未来 token id，过去输出不变；
6. `forward == step`：n=1/2/3 × n_hash=1/3，prefill+step 与从头 step 均一致；
7. 梯度：qkv/out 有梯度；表**只有被查到的行**有梯度（稀疏更新），其余行为 0；
8. 参数量/字节账：`lut_table_params` / `lut_state_bytes_total`。
