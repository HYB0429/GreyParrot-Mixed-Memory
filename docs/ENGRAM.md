# DeepSeek Engram × AttnEngram：从「动态 KV 码本」到「静 + 动双记忆」

> 对应论文：*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for
> Large Language Models*（arXiv:2601.07372，DeepSeek + 北大，2026-01）与官方参考实现
> `deepseek-ai/Engram/engram_demo_v1.py`。
> 代码：`greyparrot/engram.py`（静态 N-gram 记忆）、`greyparrot/paa_engram.py`（AttnEngram-EA）。
> 测试：`tests/paa_rkm/test_engram.py`（13 项，CPU 全部通过）。

## 1. 为什么要「更 Engram 一些」

之前仓库里的 **AttnEngram** 只做**动态（in-context）记忆**：token 离开局部窗口后，把它的
K/V 压成码本指针，读出时查表重建。它和 DeepSeek **Engram** 其实是两件互补的事：

| | DeepSeek Engram（论文） | AttnEngram（本仓库） |
|---|---|---|
| 记忆内容 | **静态局部模式**：命名实体、固定短语、n-gram 搭配 | **动态上下文**：这篇输入里出现过的 token 的 K/V |
| 地址 | **确定性哈希**：后缀 n-gram → 素数表行号（O(1)、可预取） | 学习到的码本指针（top-k / PQ 索引） |
| 写入 | **不写**（预训练得到的大表） | 在线写入（每 token 编码进码本） |
| 融合 | 层内残差：门控值 → 短卷积 → 加回 hidden | 注意力内：重建 K/V 参与同一次 softmax |

论文的机制分析指出：把局部静态依赖交给查找表，能**减轻浅层重构负担、把注意力容量让给全局上下文**
（Multi-Query NIAH 84.2 → 97.0）。这与 PAA 的诊断结论正好接上：PAA 的码本容量吃紧、
K 相对误差 0.74–0.83。于是把两者放进同一个模块：**静态 n-gram 查表 + 动态 KV 码本查表**，
就是 `AttnEngram-EA`（Engram-Augmented AttnEngram）。

## 2. 论文五件套与本仓库实现对照

| 论文部件 | 公式 / 配置 | 代码 |
|---|---|---|
| 词表压缩 `P: V → V'` | NFKC→NFD→去重音→小写→空白折叠，满射合并；128k 词表约 −23% | `engram.py::CompressedVocab`（`identity` / `from_token_texts`） |
| 后缀 N-gram 多头哈希 | `mix = ⊕_{k=0}^{n-1} (x_{t-k} · m_k)`，`idx = mix mod M_{n,j}`；`n=2..N`，每阶 K 头，表行数为**互不相同的素数**，乘子**层专属** | `engram.py::NgramHasher`（`hash_ids` / `hash_step` / `prefetch`） |
| 多头嵌入表 | 所有 `(n,头)` 表拼成一张大 Embedding，偏移寻址；`e_t = ‖_{n,k} e_{t,n,k}`，`d_mem=(N−1)·E` | `engram.py::MultiHeadEmbedding` |
| 上下文感知门控 | `α = σ( RMSNorm(h)·RMSNorm(W_K e) / √d )`，官方 demo 再加 `sign·√|s|` 稳定化；`ṽ = α·W_V e` | `engram.py::EngramBranch._gate`（`gate_norm="signed_sqrt"` 默认 / `"plain"`） |
| 多分支（mHC） | **共享**一张表 + **单个** `W_V`；每条分支独立 `W_K^{(m)}` 与门控 | `EngramConfig.branches`、`key_projs` / `norm1` / `norm2` 为 ModuleList |
| 深度可分离因果短卷积 | `Y = SiLU(Conv1D(RMSNorm(ṽ))) + ṽ`，`w=4`，`δ=N`，卷积零初始化 → 恒等起点 | `engram.py::ShortConv`（含流式 `step`） |
| 层放置 | 论文最优：Layer 2 与 Layer 15（3B 模型）；单层则越早越好 | `EngramConfig.layer_id` 决定哈希乘子；EA 中 `engram_layer_id` 可配 |
| 确定性预取 | 索引只依赖 token id，可在前向前算出、表可放 host 内存 | `NgramHasher.prefetch(input_ids)` |
| 优化器 | 嵌入表 Adam lr×5、无 weight decay；卷积零初始化 | `EngramBranch.param_groups(lr)` / `AttnEngramEA.param_groups(lr)` |

超参默认（`EngramConfig`）对应论文 12 层 / 3B 消融的小规模：`max_ngram_size=3`、
`n_heads_per_ngram=8`、`embed_dim_per_ngram=64`、`kernel_size=4`、`dilation=N`。

## 3. AttnEngram-EA：双记忆注意力

```
                    token ids ──► CompressedVocab ──► 后缀 n-gram 多头哈希（确定性、可预取）
                                                          │
                                                          ▼
                                                E_{n,k}[z]  静态嵌入表（巨大、O(1)）
                                                          │ 拼接 e_t
                                          ┌───────────────┴────────────────┐
                                          ▼                                ▼
                             W_K^{(m)} e_t, RMSNorm              W_V e_t（共享）
                                          │                                │
              hidden x_t ──► RMSNorm ──► 门控 α_t = σ(·/√d) ──► ṽ_t = α_t ⊙ W_V e_t
                                          │                                │
                                          ▼                                ▼
                                  ShortConv(SiLU) ──► 残差注入 h          门控后 value 的分支均值 mem_t
                                                                           │
                                                                    W_memK / W_memV
                                                                           ▼
    h ──► AttnEngram-PQ：窗口精确 KV ∪ 码本重建 KV ∪ **每位置 1 条静态记忆槽** ──► softmax ──► out
```

`PAAEngramConfig.static_mode` 三种注入方式：

- **`"residual"`**（DeepSeek 原味）：Engram 输出走残差流 —— `h = x + mean_m(engram_out)`，
  再做 AttnEngram-PQ 注意力；
- **`"attn"`**：不改进残差，而是把 `mem_t` 经 `mem_k / mem_v` 投影成每头**一条逐位置的 KV 槽**，
  与局部窗口、码本 token 一起参与**同一次 softmax**（softmax 分母多一项 `exp(q_t·k^mem_t/√d_h)`，
  `k^mem` 走 `internal_norm`）——注意力可以直接「读自己的 N-gram 记忆」；
- **`"both"`**：两者同时。

实现上，`AttnEngramPQ.forward / step` 新增可选参数 `mem_kv=(mk, mv)`：
`mk/mv` 形状 `(B,H,T,dh)`（整段）或 `(B,H,dh)`（单步），缺省 `None` 时行为与之前完全一致
（向后兼容，原有测试全部通过）。

## 4. 用法

```python
import torch
from greyparrot.engram import EngramConfig, EngramBranch, CompressedVocab
from greyparrot.paa_engram import AttnEngramEA, PAAEngramConfig

# 1) 单独用 DeepSeek Engram（层内静态记忆）
cfg = EngramConfig(vocab_size=129280, hidden_size=1024, branches=4,
                   max_ngram_size=3, n_heads_per_ngram=8,
                   embed_dim_per_ngram=512, layer_id=2)
eng = EngramBranch(cfg)
y = eng(hidden, input_ids)             # hidden (B,T,M,D) 或 (B,T,D) → (B,T,M,D)
y, mem, gates = eng(hidden, input_ids, return_mem=True, return_gate=True)
idx = eng.hasher.prefetch(input_ids)   # 可提前算好索引（host 表预取）

# 2) Engram 化的 AttnEngram（静态 N-gram + 动态 KV 码本）
ecfg = PAAEngramConfig(d_model=1024, n_heads=8, window=64,
                       pq_subspaces=8, pq_codes=256, static_mode="both",
                       vocab_size=129280, engram_layer_id=2,
                       branches=1, n_heads_per_ngram=8, embed_dim_per_ngram=512)
m = AttnEngramEA(ecfg)
out = m(x, input_ids)                             # 整段
out_t, st = m.step(x[:, t], input_ids[:, t], st, position=t)   # 流式

# 3) 优化器分组（论文：嵌入 lr×5、无 weight decay）
opt = torch.optim.AdamW(m.param_groups(lr=1e-3))
```

若手上有 tokenizer，可先做词表压缩再建模块：

```python
vocab = CompressedVocab.from_token_texts([tok.decode([i]) for i in range(tok.vocab_size)])
m = AttnEngramEA(ecfg_without_vocab_size, vocab=vocab)   # pad_id 自动压缩
```

## 5. 流式 / 预取 / 参数量

- **流式**：`EngramBranch.step` 维护 `state.tail`（最近 N−1 个压缩 token id，初始全 pad）与
  `ShortConv` 的 `conv_hist`（最近 `(w−1)·δ` 个归一化值，初始全零）；`AttnEngramEA.step` 组合
  `engram.step` 与 `attn.step(mem_kv=...)`。测试验证整段 `forward` 与逐 token `step` 误差 < 1e-5。
- **预取**：`NgramHasher.prefetch(ids)` / `hash_ids(ids)` 只依赖 token id，先算出 `(B,T,(N−1)K)`
  索引后可异步查表（论文：100B 表放 host 内存、吞吐损失 ≤ 2.8%）。
- **参数账**：`engram_table_params(vocab_size, K, N, E)` 给出嵌入表参数量（与 `NgramHasher`
  的素数分配逐项一致）；`EngramBranch.param_count()` 返回 `table_params / dense_params / total_params`。

例（默认每头 `5×vocab` 行，与论文 `engram_vocab_size = 5×V` 一致）：
`vocab=129280, K=8, N=3, E=512` → 每层表参数约 **6.62 亿**；`E=1280` 时每层约 **16.6 亿**，
两层合计约 33 亿——与论文 Engram-27B 的 5.7B 表参数同量级（具体取决于 `d_mem` 与各阶表行数）。
小规模测试 `vocab=1024, K=8, N=3, E=64` → 66.6 万。

## 6. 测试

```
python tests/paa_rkm/test_engram.py
```

覆盖：
1. 词表压缩：规范化等价类合并、满射、负 id 保持、torch / numpy 两种接口；
2. 哈希：与朴素参考实现逐项比对、确定性、层独立、头独立、预取一致、`hash_step` 一致；
3. 多头嵌入表偏移；
4. 短卷积：零初始化恒等、因果、`forward == step`；
5. Engram：形状、门控 ∈ (0,1)、分支独立门控、因果；
6. Engram `forward == step`（带词表压缩、2 分支、随机卷积）；
7. 梯度流到嵌入表 / `W_V` / `W_K` / RMSNorm / 短卷积；
8. AttnEngram-EA：`residual / attn / both` 三种模式的 `forward == step`、因果、静态记忆生效；
9. 零记忆槽时输出不再依赖 token id；
10. 优化器分组（嵌入 lr×5、无 decay）、参数量估算与实际一致。

## 7. 与论文的差异 / 待做

- **未做真实 CE 对比**：本机无 GPU、无权重；`AttnEngram-EA` 尚未接进 `qwen35_replace.py` /
  `llama32_replace.py` 的替换层（需要把 `input_ids` 从模型 forward 透传到 token mixer，
  并在 spec 里加 `paa_ea` 类型）。下一步：在 Qwen3.5-0.8B 上同协议对比
  `paa1` / `paa1pq` / `paa1ea(residual|attn|both)` 的 CE 与 NIAH。
- **mHC 多分支**：`EngramBranch` 支持 `branches>1` 并共享 `W_V`、分支独立 `W_K`；但 EA 的
  单流主干只有一条 hidden（多分支时广播同一 hidden 给各分支），真正的 mHC 骨架不在本仓库。
- **tokenizer 压缩**需要一个 tokenizer 的词表文本来构建 `CompressedVocab`；无 tokenizer 时
  可传 `vocab=None`（不压缩）或用 `CompressedVocab.identity(n)`。
- **层放置**：论文建议早期层（如 Layer 2）+ 中期层（Layer 15）各放一个；本模块是单层组件，
  多层放置由调用方按 `engram_layer_id` 建多个实例实现。
- **系统实现**（表分片 All-to-All、host 内存卸载预取）只保留了确定性索引接口 `prefetch`，
  未做分布式与 offload 数据搬运。
