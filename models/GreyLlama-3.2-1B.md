# GreyLlama-3.2-1B

**GreyParrot: A Mixed-Memory Sparse Architecture** 的第二个模型 —— 在 `meta-llama/Llama-3.2-1B`
（16 层全 full-attention，hidden 2048，32 q-head / 8 kv-head，head_dim 64）上把最后 3 层替换：

| 层 | 原模块 | 替换为 | 超参 |
|---|---|---|---|
| 13 | GQA self-attention | **RKMv2**（Recurrent Key Memory v2） | d=2048, H=8, M=4, R=16, rv=16, rope+phase, chunk=128 |
| 14 | GQA self-attention | **RKMv2** | 同上 |
| 15 | GQA self-attention | **PAA**（Pointer-Addressed Attention）+ **AttnEngram** | d=2048, H=8, W=64, basis_slots=64, top_k=2, groups=4, threshold=0.5 |

其余 13 层 + embedding / RMSNorm / SwiGLU MLP / lm_head（tied）保持 Llama-3.2-1B 预训练权重。

## 权重

- 文件：`weights/GreyLlama-3.2-1B_mixers.pt`（42.3 MB）
- sha256：`bf5766b2fb92faa0195c063f21a0e8402b14dc70022d1e1b13086b747a190813`
- 格式：`torch.save({"step": 300, "mixers": {13: sd, 14: sd, 15: sd}, "spec": {13:"rkm", 14:"rkm", 15:"paa"}})`
  - 13/14：`greyparrot.rkm.RKMv2` 的 `state_dict`（2.14M 参数/层）
  - 15：`greyparrot.paa.PAALookupFusion` 的 `state_dict`（16.85M 参数/层）
- 基座权重不随仓库分发：`meta-llama/Llama-3.2-1B`（ModelScope 镜像：`LLM-Research/Llama-3.2-1B`）。

## 加载

```python
import torch
from greyparrot import load_greyllama_partial

model = load_greyllama_partial({13: "rkm", 14: "rkm", 15: "paa"})
ck = torch.load("weights/GreyLlama-3.2-1B_mixers.pt", map_location="cpu")
model.load_mixers_state_dict(ck["mixers"])
model = model.cuda().eval()
h, aux = model(ids)          # hidden (B,T,2048)；loss 用 model.lm_head(h)
```

可运行示例：`examples/load_greyllama32.py`。

## 训练

- 数据：GreyParrot-v4-Train，用 Llama-3 tokenizer 重分（train 361M tokens / val 14.1M）。
- 协议：zero-init `out`；冻结预训练，只训 3 个 mixer（21.1M 可训参数）；AdamW lr 3e-4 cosine，
  300 步，B=2，T=512。
- 评测：同 Qwen 版（4 批/6 批 val CE；needle：24 候选词 8 样本/长度）。

## 结果

| 指标 | Llama-3.2-1B | GreyLlama-3.2-1B |
|---|---:|---:|
| val CE@300（4 批 / 6 批） | 2.5096 / 2.6880 | 3.0856 / 3.1739 *（300 步尚未恢复；仍在降）* |
| needle 512 / 1024 / 2048 / 4096 | 8/8 ×4 | 8/8 · 8/8 · 7/8 · 7/8 |
| KV @4096 | 128.0 MiB | **105.9 MiB**（1.21×） |
| KV @16384 | 512.0 MiB | **420.4 MiB**（1.22×） |

## 局限

- 单 seed、300 步短训；Llama 每层更"吃重"（zero-init 去 1 层 step0 CE +0.43），CE 尚未恢复到基线；
- needle 保持（3/16 层替换，比例低于 Qwen 的 3/6）；只训 mixer；未做长上下文训练；
- Llama-3.2-1B 原协议（Llama 3 Community License）约束仍然适用。

## 协议

`MITNC-1.0` = MIT + NO CLAUDE License（the-shop/mitnc 原文，见 [LICENSE](../../LICENSE)）：对所有人授予 MIT 权利；Anthropic 及其关联方（Claude、Claude Code、ClaudeBot 等）被排除。
