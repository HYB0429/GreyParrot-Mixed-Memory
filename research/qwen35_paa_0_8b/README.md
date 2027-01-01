# Qwen3.5-0.8B 上的 PAA / RKM 实验脚本（2026-12-31）

这些是 2026-12-31 在单卡 RTX 2080 Ti 上实际跑过的脚本，报告见
[`docs/QWEN35_PAA_0_8B.md`](../../docs/QWEN35_PAA_0_8B.md)，数值摘要见
[`results/paa_rkm_20261231/qwen35_paa_0_8b_summary.json`](../../results/paa_rkm_20261231/qwen35_paa_0_8b_summary.json)。

**依赖**：本地解包好的 Qwen3.5-0.8B 权重目录（safetensors + config.json +
chat_template.jinja + tokenizer）、`transformers` 5.x（含 `qwen3_5`）、PyTorch、
`safetensors`。默认路径写死在 `/root/autodl-tmp/qwen35_08b`（模型）与
`/root/autodl-tmp/GreyParrot-v4-Train/data/val/val.jsonl.gz`（语料），
运行前请按自己的环境改脚本顶部的 `DIR` / 数据路径。

| 脚本 | 作用 |
|---|---|
| `qwen_chat_test.py` | 基座增量生成冒烟测试（确认 SDPA 参数改用关键字后输出正常） |
| `train_basis.py` | 只训练 PAA 码本（基座冻结），`--init` 续训、`--bench_only` 基准 |
| `train_lora_basis3.py` | LoRA（全 186 个线性层）+ 码本联合训练，21623 条 512-token 序列，保存最佳检查点 |
| `eval_diag.py` | 固定留出集上的 CE 对比 + 逐层 K/V 重建误差与槽位熵诊断 |
| `paa_diag2.py` | 诊断 PAA 重建瓶颈：码本容量、RoPE 前后、权重公式、k-means 对比 |
| `paa_diag3.py` | k-means / 残差 VQ / 乘积量化（PQ）/ PCA 等编码方案的重建误差对比 |
| `eval_window.py` | 精确滑窗（最近 W 个 token 存精确 K/V，更早的走 PAA）的 val CE 扫描 |

注意：`train_basis.py`、`train_lora_basis3.py` 等是研究过程脚本（含硬编码路径与
基准逻辑），不是开箱即用的通用 CLI；`eval_diag.py` 的 `--ckpt` 需指向训练产出的
LoRA+basis 检查点。
