# train_v100 — V100 上的小模型训练/同台竞技脚本

- `csa2_v100.py`：照 `deepseek-ai/DeepSeek-V4.1-Flash` 的 `inference/model.py` 手写的 **可训练 CSA2**（Compressor / Indexer / Attention，Full / Reuse 模式，attn_sink，分组输出）。V100 适配：无 FP4/FP8/tilelang，投影 fp16 autocast、score/softmax/RoPE/indexer 为 fp32，训练用 dense-mask 实现 top-k，indexer 用 DSA 式 KL 蒸馏。因果性 & 对拍验证见 `test_csa2_ref.py`。
- `std_small.py`：同参数量标准 Transformer（Llama 式 pre-RMSNorm + RoPE + SDPA causal + SwiGLU）。
- `gp1b.py` / `gp1b_ar.py`：GreyParrot 1B（RKMv3×18 + PAA / + Block AttnRes）。
- `train_small.py`：78M 三方同台（`--arch csa2|gp|std`），同数据、同 batch 序列、同 lr 配方。
- `train_csa.py` / `train_ar.py` / `train_gp1b.py`：1B 规模训练。
- `tok_gpv4_v100.py`：GreyParrot-v4 parquet → uint32 token npy（GreyWhale 分词）。

## 78M 三方配置（≈同参数量、同 token 预算）
| | CSA2-small | GreyParrot-small | Std Transformer |
|---|---|---|---|
| params | 77.91M | 77.29M | 79.57M |
| layers | 10 = 2 SWA + 2×[1 Full + 3 Reuse] | 9 = 8×RKMv3 + 1×PAA | 9 |
| d / H / ff | 512 / 8 (hd 64) / 1280 | 512 / 8 / 1280 | 512 / 8 / 1280 |
| 其它 | q_lora 192, o_groups 4, o_lora 128, window 64, ratio 2, index 8×32, top-32, rope 16 | PAA slots 64, RKM chunk 64 | rope 10000 |

验证记录：CSA2 dense 训练前向 vs 官方语义（gather `topk_idxs` + `attn_sink`）参考实现 maxdiff **1.1e-8**，top-k mask 一致；因果性 diff 0；SWA-only 层 2.4e-7。
