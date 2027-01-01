# GreyParrot: A Mixed-Memory Sparse Architecture — 架构说明

> 灰鹦鹉混合记忆稀疏架构 = **PAA**（Pointer-Addressed Attention，指针寻址注意力 · 联想记忆）
> + **RKMv2**（Recurrent Key Memory v2，循环键记忆 · 循环记忆）
> + 核心组件 **AttnEngram**（Attention Engram）。

命名约定：在本仓库中 **PAA 读作 Pointer-Addressed Attention**（早期内部文档里曾用名
"Plastic Associative Attention" —— 同一算子，统一改称 Pointer-Addressed Attention）。

## 1. 总览

```
             ┌───────────────────────────── layer i ─────────────────────────────┐
  x ────────►│  ln1(x) ──► mixer ──► y ， h = x + y                               │
             │  h ──► ln2(h) ──► MLP ──► h + MLP(h)                               │
             └──────────────────────────────────────────────────────────────────┘
  mixer ∈ { PAA (含 AttnEngram 查表 KV), RKMv2, 或 base 原 attention }
```

- **PAA / AttnEngram** 负责「可写的 in-context 精确记忆」（长检索）。
- **RKMv2** 负责「把历史压进 O(1) 的递推状态」（零 per-token KV）。
- 两者可以按层混合（Mixed-Memory）、跨层共享 AttnEngram 表（Sparse）。
- 只替换少量层的 token mixer；其余层保持预训练权重（见 §5 替换协议）。

## 2. AttnEngram（核心组件：Attention Engram）

AttnEngram 位于注意力 KV 通路内部，是一张**可学习压缩表** + **指针码** + **精确回退**：

### 2.1 编码（token 离开局部窗口时）

对每个 token 的 K、V 分别做 top-k 槽位量化（k=2）：

```
sc  = k · basis[g]                     # basis: (groups, slots, dh)，按 head 分组
idx = topk(sc, k)                      # 槽位指针（int16）
w   = softmax(sc[idx])                 # 权重（fp32）
K̂  = Σ_j w_j · basis[g][idx_j]         # 重建
err = mean( (k − K̂)² ) + mean( (v − V̂)² )
```

- `err ≤ τ`（`fallback_threshold`，默认 0.5）：只存指针码；
- `err > τ`：**exact fallback** —— 把原始 k/v 放进稀疏 exact 池（代价 257 B/token/head；
  训练后 4096 长度上 fallback 比例 0%）。

### 2.2 读出（直接查表）

```
K̂_j = Σ_m w_{j,m} · basis[idx_{j,m}]          （旧 token 的 K）
logits = q · K̂ / √dh    与   q · k_window      拼接 → softmax → Σ α · V̂
```

- 与「每 token 存稠密 k/v」的实现输出逐位一致（max|Δ| = 0）——只是状态里的 **kc/vc 向量没了**。
- 状态（每 token·每 head，K=2）：`kidx/vidx` int16 4 B + `kwgt/vwgt` fp32 16 B + exact flag 1 B
  + 池索引 2 B ≈ **27 B**；对比 fp32 精确 KV 2·dh·4 B（dh=32 → 256 B）。

### 2.3 多层共享（跨层复用的 KV 表）

| 角色 | 参数 | 说明 |
|---|---|---|
| **producer** (`paa_prod`) | 完整 PAA（qkv + basis + out） | 前向时产生 K/V 与指针码，存入 `ctx` |
| **reader** (`paa_read`) | 仅 `q_proj` + `out`（2d²） | 用自己 q 调 `producer.attend(q)`，K/V 共享 |

- KV 成本按**表的数量 k** 计（不按层数）：`k × 216 B/token`（8 头）+ 每表 4.96 MiB 窗口（d=5120, W=128）。
- 实测（Qwen3.5-0.8B，共享 vs 独立，同层同训练）：CE 不掉反略好，needle 一致，可训参数 −34%/−42%。

### 2.4 PQ 变体：AttnEngram-PQ（`greyparrot/paa_pq.py`）

把 §2.1 的 top-k 软量化 basis 换成 **乘积量化（PQ）**（可选残差多阶段）：

```
G 个子空间：x_g ∈ R^(dh/G)，每个子空间一张码本 C_g ∈ R^(codes × dh/G)（K/V 各一套）
idx_g = argmin_c ‖x_g − C_g[c]‖² ，rec_g = C_g[idx_g] ，无浮点权重
stages>1 时对残差 R = x − Σ_{s'<s} rec^{(s')} 继续量化
```

- 码本可端到端学习，也可先 `fit_codebook(k, v)` 用 k-means 对齐激活分布（强烈建议）；
- exact 回退语义不变（`err_K + err_V > τ` 时存原始 k/v 到稀疏池）；
- 字节账：每 token·每 head（K/V 合算）= `2·stages·G + 3` B；G=8, stages=1 → **19 B**（原版 27 B）；
- 支持整段 `forward` / 状态 `return_state` / `step` 流式；替换模型 spec：`paa1pq` / `paa3pq` / `rkmpq`；
- 细节、测试与基准见 [PAA_PQ.md](PAA_PQ.md)。

### 2.5 查表式 AttnEngram-LUT（`paa_lut.py`，Engram 思想）

把窗口外的历史 KV 从「量化码 + 码本重建」换成 **哈希地址直接查 KV 表**：

```
a_j = hash(x_{j-n+1}, …, x_j) mod M        # 后缀 n-gram、层专属奇乘子、素数行数、可预取
K_j = E_K[a_j],  V_j = E_V[a_j]            # E_K, E_V ∈ R^{M × H × dh}，可学习参数
j ∈ (t−W, t] → 精确 q_t·k_j ； j ≤ t−W → q_t·norm(E_K[a_j])
```

- 历史 KV 状态 **0 B**（只存地址 4 B/token，或从 ids 重算）；无重建误差；表容量 M 可线性扩展；
- 梯度只落在被访问的表行（稀疏更新）；`prefetch(ids)` 给出 Engram 式确定性预取接口；
- 定位：n-gram 静态长期记忆；in-context 细节仍由窗口 W 覆盖；
- 细节/测试见 [PAA_LUT.md](PAA_LUT.md)。

### 2.5.1 LUT + PQ 结合：AttnEngram-Hybrid（`paa_hybrid.py`）

LUT（静态先验）与 PQ（动态压缩）互补，Hybrid 把两条通道合成一个模块：

```
residual_add:  K̂_j = E_K[a_j] + PQ_k(k_j − E_K[a_j])      # 表=粗码本，PQ 编残差（码级结合）
kv_gate:       K̃_j = K̂_j^PQ + λ_k ⊙ (E_K[a_j] − K̂_j^PQ)   # λ=σ(gate_logit) 逐 head/通道
attn_resid:    y_dyn  = softmax(窗口 + PQ 历史)              # 动态分支
               y_stat = softmax(窗口 + LUT 历史)              # 静态分支
               g_t = σ(w_q·q̂_t + w_y·ŷ_dyn_t + b)            # 注意力残差门控（逐 token）
               y_t = y_dyn + g_t ⊙ (y_stat − y_dyn)
```

- 字节账：PQ 码 `H·(2S+3)` B/token + 地址 `n_hash·4` B/token（G=8, H=2 时 42 B/token）；
- `residual_add` 需 `code_mode="residual"`、`kv_gate` 需 `code_mode="absolute"`、`attn_resid` 两者皆可；
- 声明的极限：门控取极端值时模块严格退化为纯 LUT 或纯 PQ（测试覆盖）；
- 细节、测试与探针结果见 [PAA_HYBRID.md](PAA_HYBRID.md)。

### 2.6 Engram 化：DeepSeek Engram 静态 N-gram 记忆 + AttnEngram-EA（`engram.py` / `paa_engram.py`）

DeepSeek Engram（arXiv:2601.07372）与 AttnEngram 是互补的两种记忆：

| | DeepSeek Engram | AttnEngram |
|---|---|---|
| 记忆 | **静态**局部模式（实体、固定短语、n-gram） | **动态** in-context KV（窗口外的 token） |
| 地址 | 确定性 n-gram 哈希（O(1)、可预取，表可放 host） | 学习码本指针（top-k / PQ 索引） |
| 写入 | 不写（预训练大表） | 在线写入（逐 token 编码） |
| 融合 | 层内残差：门控 → 短卷积 → 加回 hidden | 注意力内：重建 K/V 参与 softmax |

- `engram.py`：`CompressedVocab`（词表规范化压缩）、`NgramHasher`（后缀 2..N 阶、每阶 K 头、
  乘法-XOR、素数表、层专属奇乘子）、`MultiHeadEmbedding`、`EngramBranch`（上下文门控
  `σ(RMSNorm(h)·RMSNorm(W_K e)/√d)`、共享 W_V / 分支独立 W_K、`ShortConv` 因果短卷积零初始化）、
  `prefetch` 预取接口、`param_groups`（嵌入 lr×5 无 decay）、流式 `step`。
- `paa_engram.py`：`AttnEngramEA` 组合静态 Engram 与 `AttnEngramPQ`：
  - `static_mode="residual"`：`h = x + mean_m(engram_out)` 后做 AttnEngram 注意力；
  - `static_mode="attn"`：记忆向量 `mem_t` 经 `mem_k/mem_v` 投成每位置一条 KV 槽，
    加进同一 softmax（`AttnEngramPQ.forward/step(mem_kv=...)`）；
  - `static_mode="both"`：两者同时。
- 细节与测试见 [ENGRAM.md](ENGRAM.md)。

## 3. PAA（Pointer-Addressed Attention，指针寻址注意力 / 联想记忆）

PAA = **局部精确窗口 W** + **AttnEngram 指针查表** 共用一次 attention 读出：

```
[j ≤ t]   logits = q_t·k_j     if t−W < j ≤ t      （窗口内：原始 k，精确）
          logits = q_t·K̂_j     if j ≤ t−W         （窗口外：按指针码查表重建）
att = softmax(logits)； y = Σ α_j v_j（窗口用 v，窗外用 V̂）
```

- 读取时用 `q_t` 对指针表做内容寻址 → 「联想记忆」；
- 写入只发生在 token 离开窗口时（read-before-write），因果性有保证（causal max diff = 0）；
- 与 DeepSeek-V4.1-Flash 的 CSA2 对照（同层、同协议，见 RESULTS）：
  - CSA2-lite：窗口 + 逐通道 softmax pooling 压缩（ratio 4）+ indexer top-k + sink，512 B/token/表；
  - PAA / AttnEngram：窗口 + top-k 指针码查表，**216 B/token/表**（8 头），≈ 2.4× 更省；
  - 两者都给出「表放在 full-attention 层才省 KV」的结论（放到 O(1) 的 linear 层反而变差）。

## 4. RKMv2（Recurrent Key Memory v2，循环键记忆）

### 4.1 递推

```
S_t = a_t ⊙ S_{t−1} + k_t ⊗ (w_t ⊙ v_t)          a_t = exp(log_a_t) ∈ (0,1)^{B×T×H×M}
y_t = q_tᵀ S_t
S ∈ ℝ^{B×M×H×R×rv}      （M=4 时间尺度，H=8 头，R=16，rv=16）
```

- 每层状态：M·H·R·rv·4B = **32 KiB**（O(1)，与 T 无关）；per-token KV = 0。
- q/k 在 rank 对上做 RoPE；读出的 v 做相位旋转（relative phase）。
- 辅助损失：`reg_orth`（write 正交）、`mode_band`（模式均衡）。
- 训练端有 `loop` / `affine`（Hillis–Steele 前缀扫描）/ **`matmul`（chunkwise dual）** 三种实现；
  默认 `matmul`：

```
chunk C=128, G_t = cumsum(log_a)
decay[t,s] = exp(G_t − G_s)  (s ≤ t)
within = ((q · k_sᵀ · w_s) ⊙ decay) · v        +  exp(G_t) · q · S_{t0}
S_next = exp(G_last)·S + Σ_s exp(G_last−G_s) k_s w_s v_sᵀ
```

- 单层训练步（B=16 T=128 GPU）：loop 131–174 ms → matmul(128) **19.2–19.7 ms（6.8–8.8×）**（1.2M 配置），
  6M 配置 **6.6–12.8×**；推理 prefill T=4096：14–19 ms（affine 33 ms）。
- 与 loop 逐位等价（输出 ≤ 6.9e-7、状态 ≤ 4.1e-6、梯度 max_rel ≤ 2.4e-6、因果 0）。

## 5. 替换协议（Partial Attention Replacement）

1. 只把选中的几层 token mixer 换成 PAA 或 RKMv2；其余层（embedding / RMSNorm / MLP / lm_head）冻结。
2. 替换层 `out` 投影 **zero-init** ⇒ 初始 y=0，层退化为残差恒等（step0 CE 只略微上升）。
3. 只训练替换层 mixer（AdamW lr 3e-4，cosine，300 步，B=2 T=512）。
4. 评估：val CE（4 批/6 批，同种子）+ needle-in-haystack（24 候选项，T=512→4096）；
   KV = 运行态字节（未替换层 GQA KV + 每张表 + RKMv2 状态）。

## 6. 字节账（复算用）

- 原 GQA 层：`2(k,v) · n_kv_heads · head_dim · 2B(bf16)` 每 token 每层
  （Qwen3.5-0.8B：2048 B；Llama-3.2-1B：2048 B）。
- AttnEngram 表：`H_paa · 27 B` 每 token（K=2）+ 固定窗口 `2·d·(W−1)·4B`（若 fp32）+ 每表。
- RKMv2：`M·H·R·rv·4B`（O(1)）。
- 共享后按表数 k 计。
