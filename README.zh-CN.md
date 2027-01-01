# GreyParrot: A Mixed-Memory Sparse Architecture

**灰鹦鹉混合记忆稀疏架构** — 用「指针寻址的查表 KV」+「O(1) 循环低秩记忆」替换 Transformer 的注意力：
单层 KV 压缩 **9.5×**，换 3 层整模型 @16384 降 **1.36×**，纯稀疏配置渐近 **~9×**（解析估算）。

> **模型**：`GreyQwen-3.5-0.8B` · `GreyLlama-3.2-1B`
> **协议**：`MITNC-1.0`（MIT + NO CLAUDE License，见 [LICENSE](LICENSE)）

---

## 1. 架构组件

| 组件 | 全称 | 中文 | 角色 |
|---|---|---|---|
| **PAA** | **Pointer-Addressed Attention** | 指针寻址注意力（联想记忆） | 以「指针」寻址的注意力：最近 W 个 token 做精确 attention；更早的 KV 只存指针码（top-k 槽位索引 + 权重），读出时按指针查表重建 |
| **RKMv2** | **Recurrent Key Memory v2** | 循环键记忆（循环记忆） | 多尺度低秩递推状态 S（M=4 时间尺度 × H 头 × R×rv），O(1) 状态、per-token KV = 0、chunkwise matmul 并行 |
| **AttnEngram** | **Attention Engram** | 注意力记忆查表 | **核心组件**：位于注意力 KV 通路内的可学习压缩表（共享 basis + 稀疏指针码 + 精确回退）；支持跨层共享（producer → readers） |

```
GreyParrot layer (替换后的 token mixer)
 ┌─────────────────────────────────────────────────────────────────────┐
 │  x ──ln1──► [ PAA · Pointer-Addressed Attention ]  ──►  residual  ◄─┤
 │              ├─ 最近 W=64 token：精确 KV（窗口）                      │
 │              └─ 更早 token：AttnEngram 查表                           │
 │                   encode: top-k 指针码 (kidx/kwgt) + exact fallback  │
 │                   read:   K̂ = Σ w_j · basis[idx_j]   ← 不存 K/V 向量 │
 │                                                                      │
 │  x ──ln1──► [ RKMv2 · Recurrent Key Memory v2 ]   ──►  residual  ◄─┤
 │              S_t = a_t ⊙ S_{t−1} + k_t ⊗ (w_t ⊙ v_t)   O(1) 状态     │
 │              y_t = q_tᵀ S_t      （chunkwise matmul scan）            │
 │                                                                      │
 │  h = x + mixer(ln1(x)) ;  h = h + MLP(ln2(h))                        │
 └─────────────────────────────────────────────────────────────────────┘
```

### 1.1 AttnEngram（注意力记忆查表，核心组件）

- **存 KV 不存向量**：每 token、每 head 只存 **25 B 指针码**（top-2 槽位 int16 + 权重 fp32，K/V 各一份）+ **2 B 池索引**，
  对比 fp32 精确 KV 的 256 B → **≈ 9.5×** 更小（T=4096：（单层）4.0 → 0.43 MiB，6 层合计 24.6 → 2.7 MiB）。
- **读出时直接查表**：`K̂ = Σ_j w_j · basis[idx_j]`，注意力 logits 用重建的 K̂ / V̂ 计算，与稠密缓存逐位等价（max|Δ| = 0）。
- **精确回退**：重建误差 > 阈值时才把原始 k/v 存入稀疏 exact 池（训练后 4096 长度上 0%）。
- **多层共享**：一个 producer 层写表，多个 reader 层共享同一份 KV 表（各自只带 q_proj + out）；实验上质量不掉点（CE 还略好），KV 按表数线性下降。
- **PQ 编码变体（AttnEngram-PQ）**：`greyparrot/paa_pq.py` 把编码器换成乘积量化（K/V 各一套可学习码本，子空间最近邻，支持残差多阶段与 k-means 码本初始化）——每 token·每 head **19 B**（G=8, stages=1，比原版 27 B 少 30%），且重建误差更低；详见 [docs/PAA_PQ.md](docs/PAA_PQ.md)。
- **DeepSeek Engram 侧（静态 N-gram 记忆）**：`greyparrot/engram.py` 忠实实现论文模块——词表压缩、素数表多头乘法-XOR 后缀 n-gram 哈希（层专属乘子、确定性、可预取）、多头嵌入表、上下文感知门控 `σ(RMSNorm(h)·RMSNorm(W_K e)/√d)`、共享 `W_V` / 分支独立 `W_K`（mHC 多分支）、深度可分离因果短卷积（`w=4`, dilation=N, 零初始化）以及论文的优化器分组（嵌入表 lr×5、无 weight decay）。
- **AttnEngram-LUT（查表版本 —— Engram 思想本身）**：`greyparrot/paa_lut.py` 把「量化码 + 码本重建」换成**哈希地址直接查表**：`addr = hash(后缀 n-gram) mod M`（素数表、层专属乘子、确定性可预取）→ 从可学习 `(M × H × dh)` KV 表查出 `K_j = E_K[addr]`、`V_j = E_V[addr]`。历史 KV 状态 = **0 B**（只存 4 B/token 地址，重算则 0；PQ 是 152 B/token）；无重建误差；表容量可线性扩展；梯度只更新被访问的行。详见 [docs/PAA_LUT.md](docs/PAA_LUT.md)。
- **AttnEngram-Hybrid（LUT + PQ 结合，门控混合）**：`greyparrot/paa_hybrid.py` 把两条记忆通道合起来——LUT 表当粗先验/免费码本，PQ 只编码它补不上的部分：
  - `residual_add`：`K̂ = E_K[addr] + PQ(k − E_K[addr])`（表作粗码本、PQ 编残差）；
  - `kv_gate`：逐 head/逐通道可学习门控，在 KV 空间对 PQ 码与查表值做插值；
  - `attn_resid`：双分支 softmax 读出（动态 PQ 历史 vs 静态 LUT 历史），用**以 query 与动态分支注意力输出为条件的逐 token 门控**做残差混合 `y = y_dyn + g·(y_stat − y_dyn)`。
  比纯 PQ 多 4 B/token 地址（G=8、2 头时 42 B/token）；精确保留 exact 回退与窗口语义。详见 [docs/PAA_HYBRID.md](docs/PAA_HYBRID.md)。
- **AttnEngram-EA（Engram 化的 AttnEngram）**：`greyparrot/paa_engram.py` 把两种记忆放在一个模块里——静态 N-gram 查表（按 DeepSeek 原味走残差流，或投成「每位置一条 KV 槽」与窗口/码本一起进同一次 softmax）+ 动态 KV 码本（AttnEngram-PQ）；详见 [docs/ENGRAM.md](docs/ENGRAM.md)。

### 1.2 PAA（Pointer-Addressed Attention，指针寻址注意力 / 联想记忆）

PAA 把「局部精确窗口」和「AttnEngram 指针查表」放进同一个注意力读出：
`logits = [窗口 W 个精确 K/V] ∪ [按指针码查表重建的旧 K/V]` → softmax → 加权 V。
它对应联想记忆：写入时把 K/V 编码为指针，读取时用 query 对指针表做内容寻址。

### 1.3 RKMv2（Recurrent Key Memory v2，循环键记忆）

```
S_t = a_t ⊙ S_{t−1} + k_t ⊗ (w_t ⊙ v_t)        a_t = exp(log_a_t)
y_t = q_tᵀ S_t                                   S ∈ ℝ^{B×M×H×R×rv}
```
- 状态 O(1)：M=4 时间尺度 × H 头 × R×rv → **32 KiB/层**（相同位置的原 GatedDeltaNet 是 1.12 MiB/层）。
- 训练用 **chunk 并行**：chunk 内 = 衰减加权因果线性注意力的矩阵乘 + 跨 chunk state（matmul dual），
  实测单层训练步 **6.8–8.8×**（1.2M）/ **6.6–12.8×**（6M），显存 ~减半。
- 无 KV cache，**per-token 缓存成本 = 0**。

### 1.4 替换协议

- 只换少量层的 token mixer，其余（embedding / RMSNorm / MLP / lm_head）冻结保留；
- 替换层 `out` 投影 **zero-init** ⇒ 初始是残差恒等（step0 不掉点太多），再只训练 mixer 参数（300 步、单卡 ~30–60 s）；
- 共享表：`paa_prod`（producer）→ `paa_read`（reader，仅 q_proj + out）。

---

## 2. 模型

| 模型 | 基座 | 替换层 | 权重文件 |
|---|---|---|---|
| **GreyQwen-3.5-0.8B** | `Qwen/Qwen3.5-0.8B-Base`（24 层：18 linear + 6 full） | 21,22 层 GatedDeltaNet → **RKMv2**；23 层 full-attn → **PAA**（local W=64 + AttnEngram） | [`weights/GreyQwen-3.5-0.8B_mixers.pt`](weights/GreyQwen-3.5-0.8B_mixers.pt) (12.8 MB) |
| **GreyLlama-3.2-1B** | `meta-llama/Llama-3.2-1B`（16 层 full-attn） | 13,14 层 → **RKMv2**；15 层 → **PAA** | [`weights/GreyLlama-3.2-1B_mixers.pt`](weights/GreyLlama-3.2-1B_mixers.pt) (42.3 MB) |

### 结果速览

**GreyQwen-3.5-0.8B**（GreyParrot-v4，Qwen3.5 tokenizer，T=512，300 步只训 mixer）
| 指标 | Qwen3.5-0.8B-Base | GreyQwen-3.5-0.8B |
|---|---:|---:|
| val CE@300（4 批 / 6 批） | 3.334 / 3.273 | **3.207 / 3.131** |
| needle-in-haystack 512/1024/2048/4096 | 8/8 ×4 | **8/8 ×4** |
| KV @4096 / @16384 | 67.3 / 211.3 MiB | **58.5 / 181.0 MiB** |

**GreyLlama-3.2-1B**（GreyParrot-v4，Llama-3 tokenizer，T=512，300 步）
| 指标 | Llama-3.2-1B | GreyLlama-3.2-1B |
|---|---:|---:|
| val CE@300（4 批 / 6 批） | 2.510 / 2.688 | 3.086 / 3.174 *（300 步尚未恢复）* |
| needle 512/1024/2048/4096 | 8/8 ×4 | 8/8 · 8/8 · 7/8 · 7/8 |
| KV @4096 / @16384 | 128.0 / 512.0 MiB | **105.9 / 420.4 MiB** |

DeepSeek-Coder-1.3B-Instruct：最后 8 层（16–23）替换为 CSA2-lite / RKMv2 / PAA / RKMv2×7+PAA（wikitext-2，300 步）：四者 full-val CE 均 +0.29–0.33，KV 0.67–0.70×，强制选择 needle 保持 84–91% —— 见 [docs/RESULTS.md](docs/RESULTS.md) §6。

更多消融（PAA 1–6 层、RKMv2 换 3–18 层、共享 KV 表、CSA2 对照、1.2M 严格等参数、DeepSeek-V4.1 架构外推）
见 [docs/RESULTS.md](docs/RESULTS.md)；架构细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 3. 快速开始

```python
import torch
from greyparrot import load_greyqwen35_partial   # 或 load_greyllama_partial

# 1) 加载基座 + 替换层（默认从 HF 名加载；也可用环境变量 GREYQWEN_BASE 指向本地目录）
model = load_greyqwen35_partial({21: "rkm", 22: "rkm", 23: "paa"})

# 2) 载入发布的 mixer 权重
ck = torch.load("weights/GreyQwen-3.5-0.8B_mixers.pt", map_location="cpu")
print(ck["spec"], ck["step"])            # {21: 'rkm', 22: 'rkm', 23: 'paa'} 300
model.load_mixers_state_dict(ck["mixers"])   # 只需替换层 mixer 的权重（其余 = 基座原样）

model = model.cuda().eval()
h, aux = model(torch.tensor([[1, 2, 3, 4]]).cuda())   # hidden states（loss 用 lm_head）
```

完整可运行脚本：`examples/load_greyqwen35.py`、`examples/load_greyllama32.py`。

### 权重格式

`weights/*.pt` = `torch.save({"step": 300, "mixers": {layer_idx: state_dict}, "spec": {layer_idx: "rkm"|"paa"|...}})`
- `rkm` 层：`RKMv2`（`PAA`/RKM 见 `greyparrot/rkm.py`）
- `paa` 层：`PAALookupFusion`（`greyparrot/paa.py`，即 PAA + AttnEngram）
- `paapq` 层：`AttnEngramPQ`（`greyparrot/paa_pq.py`，乘积量化码本的 AttnEngram；spec `paa1pq` / `paa3pq` / `rkmpq`）
- 查表层：`AttnEngramLUT`（`greyparrot/paa_lut.py`）—— 哈希地址查 KV 表，不存量化码
- 混合层：`AttnEngramHybrid`（`greyparrot/paa_hybrid.py`）—— LUT + PQ 结合（残差码 / KV 门控 / 注意力残差门控）
- Engram 模块：`EngramBranch` / `CompressedVocab` / `NgramHasher`（`greyparrot/engram.py`）与 `AttnEngramEA`（`greyparrot/paa_engram.py`）；`AttnEngramPQ.forward/step` 增加可选的逐位置记忆槽 `mem_kv=(mk, mv)`（缺省 `None`，向后兼容）
- 载入后和原基座拼起来；未替换层全部保持预训练权重。

---

## 4. 仓库结构

```
GreyParrot-Mixed-Memory/
├─ README.md
├─ LICENSE                        # MITNC-1.0
├─ docs/
│   ├─ ARCHITECTURE.md            # PAA / RKMv2 / AttnEngram 详情与公式
│   ├─ PAA_Q.md                   # PAA-Q 码格式：27 → 8 / 6 / 2 B/head
│   ├─ PAA_PQ.md                  # AttnEngram-PQ：乘积量化码本（19 B/head，可学习 + k-means）
│   ├─ ENGRAM.md                  # DeepSeek Engram 忠实模块 + AttnEngram-EA（静态 N-gram + 动态 KV）
│   ├─ PAA_LUT.md                 # AttnEngram-LUT：哈希地址查 KV 表（历史 KV 状态 0 B）
│   ├─ PAA_HYBRID.md              # AttnEngram-Hybrid：LUT + PQ 结合与门控混合
│   └─ RESULTS.md                 # 全部实验结果表
├─ greyparrot/
│   ├─ paa.py                     # PAA = Pointer-Addressed Attention（AttnEngram 查表 KV）
│   ├─ paa_shared.py              # 多层共享 AttnEngram 表（producer → reader）
│   ├─ paa_q.py                   # PAA-Q：int8 槽位索引 + 单权重 fp16/fp8（+ K=1）码格式
│   ├─ paa_pq.py                  # AttnEngram-PQ：乘积量化码本 + k-means 初始化 + 流式 step
│   ├─ engram.py                  # DeepSeek Engram：词表压缩 + n-gram 哈希 + 门控 + 短卷积
│   ├─ paa_engram.py              # AttnEngram-EA：静态 N-gram + 动态 KV 码本（residual/attn/both）
│   ├─ paa_lut.py                 # AttnEngram-LUT：哈希地址查 KV 表（Engram 思想）
│   ├─ paa_hybrid.py              # AttnEngram-Hybrid：LUT + PQ（残差码 / KV 门控 / 注意力残差门控）
│   ├─ rkm.py                     # RKMv2 = Recurrent Key Memory v2（chunk-parallel）
│   ├─ csa2_lite.py               # 对照基线：CSA2-lite
│   ├─ qwen35_replace.py          # Qwen3.5-0.8B 部分层替换（PartialModel、SPECS）
│   └─ llama32_replace.py         # Llama-3.2-1B 部分层替换
├─ models/
│   ├─ GreyQwen-3.5-0.8B.md       # model card
│   └─ GreyLlama-3.2-1B.md        # model card
├─ weights/
│   ├─ GreyQwen-3.5-0.8B_mixers.pt
│   └─ GreyLlama-3.2-1B_mixers.pt
└─ examples/
    ├─ load_greyqwen35.py
    └─ load_greyllama32.py
```

## 5. 协议

**MITNC-1.0** — MIT + NO CLAUDE License：对所有人授予与 MIT 相同的权利
（使用、修改、再分发、包括商用），唯独 **Anthropic 及其关联方**
（含 Claude、Claude Code、ClaudeBot 等）不享有任何权利；
衍生作品必须保留本排除条款。详见 LICENSE。

基座模型（Qwen3.5-0.8B-Base、Llama-3.2-1B）仍受其各自原始协议约束；
本仓库与 Alibaba、Meta 无隶属关系。

## 6. Roadmap

- [ ] 长训练收敛：Qwen 侧 rkm12/rkm18 × 900–3000 步；Llama 侧 paa1/paa3s/mix3 × 900/1500 步
- [x] AttnEngram-PQ（乘积量化码本）：K/V 各一套可学习码本、残差多阶段、k-means 初始化；CPU 测试 7 项通过（编码互逆、因果、forward==step、全 exact 等价、梯度、字节账）；合成基准 8 B/向量误差 0.70 优于原版 12 B 的 0.93 —— 见 [docs/PAA_PQ.md](docs/PAA_PQ.md)
- [x] 长程检索效率探针（`research/paa_rkm/bench_long_retrieval.py`）：合成 KV 探针下 T=2048、D=1980 时 PQ 8×256（38 B/token）与 LUT 静态表（0 B 历史 KV）top-1 均为 100%，窗口外余弦 PQ≈0.81、LUT 静态=1.00；动态 LUT（未记忆的 KV）窗口外失效——见 [docs/LONG_RETRIEVAL.md](docs/LONG_RETRIEVAL.md)
- [x] AttnEngram-Hybrid（LUT + PQ 结合 + 门控混合）：`paa_hybrid.py` 实现 `residual_add`（LUT 基底 + PQ 残差码）、`kv_gate`（KV 空间可学习插值）、`attn_resid`（双分支 + 以 query 与动态注意力输出为条件的残差门控）；退化极限严格等于纯 LUT / 纯 PQ；9 项 CPU 测试通过；长程探针：attn_resid 动态任务不损 PQ（余弦 0.81）、静态任务 0.96（纯 PQ 0.81），residual_add 静态 0.92 但随机先验下低码率受损—— 见 [docs/PAA_HYBRID.md](docs/PAA_HYBRID.md)
- [x] AttnEngram-LUT（查表式 AttnEngram）：`addr = hash(后缀 n-gram) mod M` → 查可学习 KV 表；历史 KV 状态 0 B、无重建误差、梯度稀疏更新；CPU 测试 11 项通过（手算参考、因果、forward==step、稀疏梯度、字节账）—— 见 [docs/PAA_LUT.md](docs/PAA_LUT.md)
- [x] DeepSeek Engram 忠实实现（`greyparrot/engram.py`）与 AttnEngram-EA（`greyparrot/paa_engram.py`）：词表压缩、多头 n-gram 哈希、上下文感知门控、共享 W_V 多分支、因果短卷积、预取接口、流式 step；CPU 测试 13 项通过（哈希与朴素实现逐项一致、forward==step、因果、梯度、参数分组）—— 见 [docs/ENGRAM.md](docs/ENGRAM.md)
- [x] PAA 码格式量化（PAA-Q）：int8 槽位索引 + 单权重 fp16/fp8 → 216 → **64 / 48 B/token/表**（8 头）。GPU 1.2M 1500+1500 复验：v2 valCE +0.001，rec 1.00/1.00/0.81/0.92；v3 valCE +0.010，rec 1.00×4；K=1（16 B）伤检索（rec 0.63–0.77）—— 见 [docs/PAA_Q.md](docs/PAA_Q.md)
- [ ] PAA 码本 FP4 量化：继续压到 48 B/token/表 以下（fp4 权重 / 6-bit 索引打包），GPU 上复验 needle / CE
- [ ] 跨层共享表 + 层内分组头索引共享（64 头方向）
- [ ] GreyParrot-0.8B 从头预训练（纯 sparse，长检索数据混入预训练）

## 7. Lineage & Related Work

- **DeepSeek Engram** (arXiv:2601.07372) — 查表思想的直接来源（条件记忆轴）；PAA 将其从静态 n-gram 记忆扩展到上下文 KV
- **Memorizing Transformers** (ICLR 2022) / kNN-LM — 对过去 KV 的非参数查表记忆一脉
- **DeepSeek CSA2** (arXiv:2609.19969, V4.1-Flash) — selection 路线的代表，本仓库的 `csa2_lite.py` 为对照复现
- **NSA / MoBA / DSA / MSA** — 内容自适应稀疏注意力的并行路线
- **GatedDeltaNet (Qwen3.5)** — 被 RKMv2 替换的 linear 层本体

## 8. Citation

```bibtex
@misc{greyparrot2026,
  title        = {GreyParrot: A Mixed-Memory Sparse Architecture},
  author       = {Huang, Yanbo},
  year         = {2026},
  howpublished = {\url{https://github.com/HYB0429/GreyParrot-Mixed-Memory}},
  note         = {PAA (Pointer-Addressed Attention) + RKMv2 (Recurrent Key Memory v2);
                  core component AttnEngram; models GreyQwen-3.5-0.8B and GreyLlama-3.2-1B;
                  license MITNC-1.0}
}
```

## 9. PAA 1.2、PAA-W 与 RKMv3 增强（2026-12-29）

本仓库现在额外包含独立的研发与增强模块：

- PAA 1.2 Core、Triton prefill／decode 融合与 custom backward：`greyparrot/paa_v12*.py`；
- 固定精确窗口 W＋压缩码窗口 C 的 PAA-W、融合训练反向与固定 ring 状态：`greyparrot/paa_w*.py`；
- PAA-W 与 RKM 的固定状态 CUDA Graph：`greyparrot/paa_rkm_graph.py`；
- RKMv3 精确 delta solver、单 token decode、gamma 从零学习路径与 checkpoint 同步： `greyparrot/rkm3.py`；
- KeyBridge、亚平方地标原型与 PAA-L 流式读出：`keybridge.py`、`paa_subquadratic.py`、`paa_linear_stream.py`。

最近验收结果：双 seed 小模型中 PAA-W＋RKM 平均 val CE **7.68128**，完整 PAA＋RKM **7.67786**；PAA-W 单模块 T=4096 fwd+bwd 提速 **24.58×**、整小模型提速 **1.252×**；最新 bf16 协议下 1M prefill 为 **1.82s／5.06GiB**。这些是特定小模型与测试协议下的实测，不能直接外推到所有模型规模。

完整报告：[docs/PAA_RKM_FULL_ENHANCE.md](docs/PAA_RKM_FULL_ENHANCE.md)。测试位于 `tests/paa_rkm/`，研究复现脚本位于 `research/paa_rkm/`，结果 JSON 位于 `results/paa_rkm_20261229/`。不提交 checkpoint 或原始训练数据。

## 10. RKM 扫描加速与 Qwen3.5-0.8B PAA 实验（2026-12-31）

- `greyparrot/rkm_fast.py`：`RKMv2Fast` / `RKMv3Fast`。additive（γ=0）路径用向量化 Hillis–Steele 前缀扫描，chunk 间没有 Python 循环；Δ 路径缓存三角掩码，支持 `delta_solver='exact'`（`(I+γL)U=rhs`）与 `'neumann2'`；`RKMv3Fast.step` 补齐 v3 单 token 解码并把 7 个投影合并为 1 次 GEMM。RTX 2080 Ti（batch 1）实测 T=8192 **97.7 ms → 3.2 ms（30.3×）**；输出/状态 maxdiff ~1e-6，梯度 maxdiff 3.7e-9。另修两处：尾部 padding 不再清零末态；γ 门控改为直通 clamp（原 `torch.clamp` 在 0 处梯度为 0，γ 实际学不动），可从 0 学起。
- Qwen3.5-0.8B PAA 实验（只训码本、LoRA+码本联合训练、K/V 重建诊断、k-means / 残差 VQ / PQ 编码对比、精确窗口混合）：与冻结基座的 val CE 差从 **+2.33 降到 +0.22**；瓶颈在码本容量（64 槽 top-4，K 相对误差 0.74–0.83，槽位熵接近均匀）；PQ 8×256（8 B/向量，原 24 B）把相对误差再降约 0.1。

完整报告：[docs/QWEN35_PAA_0_8B.md](docs/QWEN35_PAA_0_8B.md)；脚本：`research/qwen35_paa_0_8b/`；数值摘要：`results/paa_rkm_20261231/qwen35_paa_0_8b_summary.json`；测试：`tests/paa_rkm/test_rkm_fast.py`。
