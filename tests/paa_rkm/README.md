# PAA／RKM 单元与数值测试

这些脚本为手动可执行测试，覆盖：

- RKMv3 exact delta、gamma 从零学习、delta_path 开关、checkpoint 同步；
- PAA-W 固定 ring、exact fallback、非零 position offset 与状态交接；
- PAA-W 与 RKMv3 CUDA Graph 输出和状态一致性；
- PAA 1.2、PAA-W custom backward 和融合 kernel；
- KeyBridge 零门控起点与梯度路径；
- 地标亚平方原型与 `alpha=1` 端点；
- RKM 加速版 `RKMv2Fast` / `RKMv3Fast`：向量化前缀扫描、Δ exact 解、step 解码、γ 直通梯度（CPU/CUDA 均可跑）；
- AttnEngram-PQ（`test_paa_pq.py`）：乘积量化编解码互逆、因果性、forward/step 等价（含全 exact 与混合回退）、
  k-means 码本拟合、梯度、字节账（CPU/CUDA 均可跑）。
- AttnEngram-LUT（`test_paa_lut.py`）：哈希地址查表 KV（手算参考、因果、forward==step、
  ngram/多头哈希语义、稀疏梯度、字节账）。
- AttnEngram-Hybrid（`test_paa_hybrid.py`）：LUT + PQ 结合（residual_add / kv_gate / attn_resid ×
  absolute/residual 码）的因果、forward==step、退化极限（门控极端 == 纯 LUT / 纯 PQ）、
  全 exact 参考、残差码本拟合、梯度、字节账。
- DeepSeek Engram（`test_engram.py`）：词表压缩、N-gram 多头哈希（与朴素实现逐项比对、预取）、
  多头嵌入表、因果短卷积、上下文门控、多分支、forward/step 等价、梯度、参数分组；
  AttnEngram-EA（residual/attn/both 三模式）forward/step 等价、因果、静态记忆生效。

运行环境需要 PyTorch；标有 Triton／融合／Graph 的测试需要对应 GPU 与 Triton。V100（sm70）使用 fp32 指针和累加的 kernel 配置。示例：

```bash
python tests/paa_rkm/test_rkm3_enhanced.py
python tests/paa_rkm/test_paa_w.py
python tests/paa_rkm/test_paa_rkm_graph.py
python tests/paa_rkm/test_paa_w_backward.py  # 需要 Triton
python tests/paa_rkm/test_rkm_fast.py          # CPU 或 CUDA 均可
python tests/paa_rkm/test_paa_pq.py            # CPU 或 CUDA 均可
python tests/paa_rkm/test_engram.py            # CPU 或 CUDA 均可
python tests/paa_rkm/test_paa_lut.py           # CPU 或 CUDA 均可
python tests/paa_rkm/test_paa_hybrid.py        # CPU 或 CUDA 均可
```
