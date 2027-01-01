# 复现实验脚本

这里保留研发时实际运行的训练与基准脚本，用于审计结果和修改配置后复现。

注意：部分脚本仍含原研究机的数据或输出默认路径（例如 `/root/autodl-tmp/gp1b/`）。运行前请按自己的环境修改 `train_*.py` 中的数据路径、输出目录，或用脚本的 `--out`、`--steps` 等参数覆盖。本目录不是无需配置的通用 benchmark CLI。

- `train_paa_rkm_compare.py`：完整 PAA、PAA-W、local-only、PAA-L 与 RKM 的同初始化／同 batch 对照，支持多上下文 CE。
- `train_recall_compare.py`：随机距离单 needle 键值召回。
- `train_keybridge_real.py`：KeyBridge 门控方向的真实语料对照。
- `bench_paa12.py`：PAA 1.2 Core 训练基准。
- `bench_backward_fused.py`：custom backward 与参考训练基准。
- `bench_full_enhance.py`：PAA-W 训练、RKM scan、Graph decode 综合性能测试。
- `final_long_regression.py`：真实 1M prefill state、长位置 Graph 和 RKM 位置回归。
- `aggregate_quality.py`：聚合双 seed 结果；其默认 root 也需按输出目录修改。
- `bench_long_retrieval.py`：长程检索效率探针（CPU、无需训练）：合成 KV 探针下对比
  full / window / PAA-basis / AttnEngram-PQ / AttnEngram-LUT / AttnEngram-Hybrid（LUT+PQ 的
  residual_add / kv_gate / attn_resid 及静态表）的距离-准确率/余弦、state 字节与 forward 延迟；
  结果见 `../../docs/LONG_RETRIEVAL.md` 与 `../../docs/PAA_HYBRID.md`。

所有 benchmark 结果同时保存在 `results/paa_rkm_20261229/`，测试断言与实测数值见 `docs/PAA_RKM_FULL_ENHANCE.md`。

Qwen3.5-0.8B 上的 PAA 训练、诊断与滑窗实验脚本见 [`../qwen35_paa_0_8b/`](../qwen35_paa_0_8b/)，报告见 `docs/QWEN35_PAA_0_8B.md`，结果见 `results/paa_rkm_20261231/`。
