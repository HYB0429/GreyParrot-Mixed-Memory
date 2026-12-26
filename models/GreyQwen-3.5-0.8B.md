# GreyQwen-3.5-0.8B

**GreyParrot: A Mixed-Memory Sparse Architecture** 的第一个模型 —— 在 `Qwen/Qwen3.5-0.8B-Base` 上把
最后 3 层的 token mixer 替换为 GreyParrot 的组件：

| 层 | 原模块 | 替换为 | 超参 |
|---|---|---|---|
| 21 | GatedDeltaNet（linear_attention） | **RKMv2**（Recurrent Key Memory v2） | d=1024, H=8, M=4, R=16, rv=16, rope+phase, chunk=128 |
| 22 | GatedDeltaNet（linear_attention） | **RKMv2** | 同上 |
| 23 | GQA（full_attention） | **PAA**（Pointer-Addressed Attention）+ 核心组件 **AttnEngram** | d=1024, H=8, W=64, basis_slots=64, top_k=2, groups=4, threshold=0.5 |

其余 21 层（0–20，含 18 层 GDN 与其余 full-attn 层）+ embedding / RMSNorm / SwiGLU MLP / lm_head 保持
Qwen3.5-0.8B-Base 预训练权重。

## 权重

- 文件：`weights/GreyQwen-3.5-0.8B_mixers.pt`（12.8 MB）
- sha256：`f7f48cf1a24254c26bc0383c549372c740acd64b3c86467c666890b516775106`
- 格式：`torch.save({"step": 300, "mixers": {21: sd, 22: sd, 23: sd}, "spec": {21:"rkm", 22:"rkm", 23:"paa"}})`
  - 21/22：`greyparrot.rkm.RKMv2` 的 `state_dict`（1.07M 参数/层）
  - 23：`greyparrot.paa.PAALookupFusion` 的 `state_dict`（4.23M 参数/层）
- 基座权重不随仓库分发：请用原版 `Qwen/Qwen3.5-0.8B-Base`（HuggingFace / ModelScope：`Qwen/Qwen3.5-0.8B-Base`）。

## 加载

```python
import torch
from greyparrot import load_greyqwen35_partial

model = load_greyqwen35_partial({21: "rkm", 22: "rkm", 23: "paa"})
ck = torch.load("weights/GreyQwen-3.5-0.8B_mixers.pt", map_location="cpu")
model.load_mixers_state_dict(ck["mixers"])
model = model.cuda().eval()
h, aux = model(ids)          # hidden (B,T,1024)；loss 用 model.lm_head(h)
```

可运行示例：`examples/load_greyqwen35.py`。

## 训练

- 数据：GreyParrot-v4-Train，用 Qwen3.5 tokenizer 重分（train 306M tokens / val 11.1M）。
- 协议：zero-init `out`（初始 = 残差恒等）；冻结预训练，只训 3 个 mixer（6.4M 可训参数）；
  AdamW lr 3e-4 cosine，300 步，B=2，T=512。
- 评测：val CE（B=2 T=512 固定种子，4 批=4096 tokens / 6 批=6144 tokens）；
  needle-in-haystack（24 候选词，8 样本/长度，T=512/1024/2048/4096）。

## 结果

| 指标 | Qwen3.5-0.8B-Base | GreyQwen-3.5-0.8B |
|---|---:|---:|
| val CE@300（4 批 / 6 批） | 3.3342 / 3.2734 | **3.2072 / 3.1310** |
| needle 512 / 1024 / 2048 / 4096 | 8/8 ×4 | **8/8 ×4** |
| KV @4096 | 67.3 MiB | **58.5 MiB**（1.15×） |
| KV @16384 | 211.3 MiB | **181.0 MiB**（1.17×） |

（同 3 层若用 3 个独立 PAA 表：CE 3.4265/3.3368、needle 1/8·0/8·3/8·2/8；本模型 = RKM2+PAA1 的混合配置。）

## 局限

- 单 seed、300 步短训；训练上下文 T=512，长检索外推到 4096；
- 只替换 3 层、只训 mixer；未做长上下文训练；
- Qwen3.5-0.8B-Base 原协议约束仍然适用。

## 协议

`MITNC-1.0` = MIT + NO CLAUDE License（the-shop/mitnc 原文，见 [LICENSE](../../LICENSE)）：对所有人授予 MIT 权利；Anthropic 及其关联方（Claude、Claude Code、ClaudeBot 等）被排除。
