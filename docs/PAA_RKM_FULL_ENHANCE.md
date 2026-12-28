# PAA／RKM 全方位增强与验收报告

日期：2026-12-29  
硬件：Tesla V100-PCIE-32GB  
范围：PAA-W 训练与 decode、RKMv3 delta／decode、PAA＋RKM 真实质量、受控召回、1M 推理回归。

## 一、交付结论

本轮形成三条可独立启用的稳定路径：

1. **长上下文推荐路径**：`PAAWTrainFused + RKMv3(delta_path=True, delta_solver='exact')` 训练；`PAAWGraph + RKM3Graph` 推理。
2. **短序列精确路径**：完整 PAA 仍是精确参考；短序列下其大规模 matmul 可能比 Python 窗口 gather 更快，不应仅因 PAA-W 渐近复杂度更低就强行替换。
3. **兼容／消融路径**：`PAAW.forward` 保留参考 autograd；RKM `delta_path=False` 为加性写；`neumann2` 仅作旧版近似对照，不作默认无损路径。

PAA-W 的两个 seed 平均 val CE 为 **7.68128**，完整 PAA 为 **7.67786**，差 **0.00342**。在当前预算内未观察到明确平均质量损失；PAA-W 的 1024-token CE 均值还略低于完整 PAA。受控单 needle 任务中，四种 PAA＋RKM 组合均学会 24～192 token 召回，但此结果不能外推为复杂长文检索已解决。

## 二、核心工程增强

### 2.1 RKMv3 精确 delta chunk

旧路径用二阶 Neumann 展开近似 `(I + γL)U = rhs`。现默认改为 `torch.linalg.solve_triangular` 精确下三角求解：

- γ＝0.73 时，chunk 与逐 token 参考输出最大差 **1.1921e-7**，状态最大差 **3.5763e-7**。
- 同设置旧 Neumann2 输出相对误差 **1.2039%**，证明大 γ 下不能把它当无损精确路径。
- γ 可从 0 获得非零梯度；真实训练后各模型最终平均 |γ| 约 **0.00304～0.00478**，说明 delta 已实际学习。
- `delta_path=False` 时，即使 gamma 参数非零，chunk 和参考递推也都严格走加性写。

### 2.2 RKMv3 真正的 decode

新增 RKMv3 单 token `step`，不再继承不兼容的 RKMv2 接口。包含：

- per-(head,mode) decay 与 β；
- per-mode value；
- delta 纠错写；
- `(B,H,M,R,rv)` 固定状态；
- RoPE／phase 动态位置。

prefill→逐 token decode 与整段 forward 最大差 **1.7881e-7**。Graph 位置使用 GPU 标量并图内自增，避免 replay 永远使用同一个位置角。

### 2.3 PAA-W 单槽逐出

旧 decode 每步编码整个 raw window。新实现利用：

- 每步唯一逐出位置为 `t-W+1`；
- 该位置与当前写入位置在 raw ring 中同槽；
- 先编码该槽并写入 code ring，再覆盖为当前 K/V。

同时去除 `.item()` 和 `bool(evict.any())` 同步，`next_position` 改为原地累加。另补齐 bf16 autocast 下 prefill state 和 decode code 更新的 dtype 统一。

### 2.4 PAA-W 融合训练 backward

`prefill_paa_w_fused_train` 将历史严格限制为最近 C 个压缩码位置，保留最近 W 个原始精确位置：

- 前向每 query 只保存 LSE；
- 反向重算注意力，不物化完整 T×T P／dS；
- dQ query 并行，历史与局部 dK/dV key 并行；
- `_encode`、K norm、exact fallback、qkv、basis、out 仍由 PyTorch autograd 处理；
- 复杂度 **O(T·(W+C))**。

12 组形状／fallback 梯度对照中，输出相对误差约 **2e-7～3.6e-7**，输入与参数梯度最大相对误差约 **1.2e-6**。

## 三、真实语料双 seed 对照

配置：d=128、4 层、4 heads、vocab=102400、W=32、C=64、T=256、batch=4、600 step。每个变体、每个 seed 训练 **614,400 token**；共享初始权重、验证集和 batch 顺序。RKM 全部使用 `delta_path=True + exact solver`。

| 变体 | seed 2026 CE | seed 2027 CE | 双 seed 均值 | 512-token CE 均值 | 1024-token CE 均值 |
|---|---:|---:|---:|---:|---:|
| 完整 PAA＋RKM | 7.68084 | 7.67487 | **7.67786** | 7.78067 | 7.74469 |
| PAA-W＋RKM | 7.68682 | 7.67574 | **7.68128** | 7.78388 | **7.73537** |
| local-only PAA＋RKM | 7.68669 | 7.69184 | 7.68926 | 7.79468 | 7.74721 |
| PAA-L＋RKM | 7.68126 | 7.68674 | 7.68400 | 7.78992 | 7.73860 |

解读：

- PAA-W 相对完整 PAA 的平均 CE 差仅 **+0.00342**，小于 seed 间波动，当前没有可证明的窗口质量损失。
- local-only 在第二 seed 上更弱，保留压缩码窗口比单纯删掉它更稳。
- PAA-L 没有表现出足以替代 PAA-W 的一致 CE 优势。
- 这些是小模型、有限 token 预算结果，不代表 78M／1B 已完成同等级训练验证。

## 四、受控键值召回

另用 2 层、vocab=64 的同族模型训练单 needle 键值召回：随机距离 8～200，600 step、batch=16、共 9600 个样本，seed=2026。

| 变体 | 24 | 48 | 80 | 96 | 128 | 192 |
|---|---:|---:|---:|---:|---:|---:|
| 完整 PAA＋RKM | 100% | 100% | 100% | 100% | 100% | 100% |
| PAA-W＋RKM | 100% | 100% | 100% | 100% | 100% | 100% |
| local-only PAA＋RKM | 100% | 100% | 100% | 100% | 100% | 100% |
| PAA-L＋RKM | 100% | 100% | 100% | 100% | 100% | 100% |

四种组合在 300 step 时已全部分辨这些距离。128／192 超过 PAA-W 的 W＋C＝96，也超过 local-only 的 W＝32，说明 RKM 能学会在此简单任务中接续跨窗口信息。但 local-only 也达到 100%，所以该任务不能用来证明压缩码窗口必要；其必要性仍需多 needle、干扰项和真实长文检索进一步压力测试。

## 五、训练性能

### 5.1 PAA-W 单模块 fwd＋bwd

配置：B=1、d=128、H=4、W=64、C=512。

| T | 参考 ms | 融合 ms | 加速 | 参考峰值 MiB | 融合峰值 MiB |
|---:|---:|---:|---:|---:|---:|
| 256 | 82.518 | 5.201 | **15.87×** | 232.4 | 23.2 |
| 1024 | 126.906 | 5.128 | **24.75×** | 681.8 | 72.4 |
| 4096 | 161.676 | 6.579 | **24.58×** | 2478.4 | 190.1 |

完整真实小模型（含 RKM、embedding、tied logits）fwd＋bwd：

- **294.122→234.991ms，1.252×**；
- 峰值 **1869.4→1729.6MiB**。

因此“单模块 24.6×”不能误写成“整模型 24.6×”；整模型其他部分已成为主要瓶颈。

### 5.2 RKM chunk fwd＋bwd

配置：B=2、T=1024、d=128、chunk=32。

| 路径 | ms | 峰值 MiB | 说明 |
|---|---:|---:|---|
| exact delta | **167.166** | 182.6 | 默认精确路径 |
| Neumann2 | 174.142 | 186.8 | 旧近似；本形状反而略慢 |
| additive | 123.845 | 159.7 | 更快，但不学习 delta |

精确 solver 相比 Neumann2 快约 **4.2%**，因此本任务中没有必要为了速度保留大 γ 近似。

## 六、Graph decode

### 6.1 生产形状基准

PAA-W：d=768、H=12、W=64、C=512，fp32 state。

| B | eager ms/token | Graph ms/token | 加速 | 固定 state |
|---:|---:|---:|---:|---:|
| 1 | 3.753 | **0.583** | **6.44×** | 3.568MiB |
| 4 | 3.903 | **0.881** | **4.43×** | 14.273MiB |

RKM：d=512、H=8、M=4、R=16、rv=8。

| B | eager ms/token | Graph ms/token | 加速 |
|---:|---:|---:|---:|
| 1 | 1.740 | **0.146** | **11.89×** |
| 4 | 1.924 | **0.158** | **12.21×** |

数值验收：PAA-W Graph 与整段 forward 最大差 **2.3842e-7**、最终状态差 0；RKM Graph 最大差 **1.9372e-7**、最终状态差 **5.9605e-7**。

### 6.2 真实 1M 状态回归

最新协议：d=768、H=12、W=64、C=512、bf16 autocast prefill，流式 segment=16384。

- 1,048,576 token prefill：**1.8216s**；
- 峰值：**5.063GiB**；
- bf16 ring state：**1.8368MiB/层**；
- 从该真实 1M state 继续 decode：eager **3.2566ms/token**，Graph **0.7392ms/token**，**4.41×**；
- PAA-W eager／Graph 输出差 **0**，逐字段状态验收通过；
- RKM 在 position=1,048,576 的 eager／Graph 输出和状态差均为 **0**，下一位置为 1,048,577。

这些是推理结果，不表示已完成 1M 融合训练。

## 七、回归与可回退交付

最终全部通过：

- PAA-W 非零 position offset、exact fallback、C 覆盖全历史等价、1500 步固定 ring；
- RKM gamma=0 等价、gamma 从 0 学习、checkpoint 路径同步、chunk／逐 token／decode 一致；
- PAA-W 与 RKM Graph 输出和状态；
- PAA-W custom backward 输入与参数梯度；
- 真实 1M prefill→bf16 state→Graph decode。

服务器权重目录：`/root/autodl-tmp/paa_rkm_full_enhance/`。真实语料与召回共 **24 个 best/final checkpoint** 均保留；`results/checkpoint_manifest.json` 记录路径、字节数、SHA256 和 RKM gamma 统计。修改前源码备份仍在：`/root/autodl-tmp/backup_before_paa12_20261228_232345/`。

## 八、后续优先级

1. 在 78M 规模做相同 token 预算的多 seed 比赛，验证小模型 CE 结论能否放大。
2. 用多 needle、高干扰、键冲突和真实长文检索继续压测 PAA-W 与 RKM 的分工。
3. 整模型训练只剩 1.25× 后，下一瓶颈是 RKM projection／scan、logits 与其他调度，而不是继续孤立优化 PAA-W kernel。
4. Graph 已解决 decode host 开销；若还要降低 PAA-W 单 token 计算，应做固定 C 的 Triton decode 融合，而不是恢复全窗口编码。


---

## 九、同批提交的 PAA 1.2 与 KeyBridge 模块

本提交还包含此前在服务器上研发并验证的 PAA 1.2 代码，便于从同一仓库基线复现：

- `paa_v12.py`：PAA 1.2 Core、状态交接和 `PAA12CandidateGraph`。训练 chunk=256、T=4096 时，相对 Core C=512 的时间约 **188.21→138.69ms**（-26.3%），峰值显存约 **1451→1193MiB**（-17.8%）。
- `paa_v12_fused.py`：Triton prefill 与 decode 融合。prefill T=4096 为 **20.85→11.93ms（1.75×）**；decode B=4、Mx=1024 为 **1.185→0.579ms（2.05×）**。截断率通过 `last_dropped` 显式报告。
- `paa_v12_backward.py`：精确 PAA 的 custom backward。T=4096 完整模块 fwd+bwd 为 **138.61→51.61ms（2.68×）**，显存约 **1173→1013MiB**。
- `paa_subquadratic.py`：地标块均值亚平方原型。`alpha=1` 与精确端点一致；较小 alpha 可能稀释稀有 Key，不把它宣称为无损加速。
- `keybridge.py`：PAA↔RKM 独立状态、Key 接口交互。零门控保证起点一致；真实语料三个 seed 未观察到可证明 CE 收益，因此默认仍作研究模块而非推荐生产配置。
- `paa_linear_stream.py`：PAA-L 流式槽位状态读出；与原 PAA-L 小形状输出 diff=0，适合避免预生成全序列特征。

模块对应测试位于 `tests/paa_rkm/`，训练／benchmark 脚本位于 `research/paa_rkm/`，各阶段 JSON 证据位于 `results/paa_rkm_20261229/`。
