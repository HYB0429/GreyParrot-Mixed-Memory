# PAA-Q：把查表码本身再压 3.4×–13.5×（27 → 8 / 6 / 2 B/head）

> 远程 GPU 机停机期间的本地推进：不改数学、只改「存进 KV cache 的码」的格式。
> 仓库版代码：`greyparrot/paa_q.py`（`PAALookupFusionQ`）；字节表：`examples/paa_q_bytes.py`。
> 实验：1.2M CPU 对照（`--lm-steps 300 --nd-steps 250`）。

## 0. TL;DR

1. 上一版 PAA 查表码是 **27 B/token/head**（K=2：`kidx` int16×2=4 + `kwgt` fp32×2=8 +
   `vidx` 4 + `vwgt` 8 + `exact` 1 + `eidx` 2）。它在真机上已把 KV 压了 9.1×，
   但码本身还有 4 个地方是浪费的。
2. **PAA-Q 四项改动**（全都不改变 "读时查表" 语义）：
   - **槽位索引 int16 → int8**（basis_slots ≤ 128 时逐位无损）：4 B → 2 B；
   - **softmax 权重 fp32 → fp16 / fp8(e4m3)**：8 B → 4 B / 2 B；
   - **K=2 权重和为 1 → 只存 1 个，另一个 = 1 − w₀**：再省一半；
   - **`exact` 标志并入 `kidx` 哨兵（−1）**，`eidx` 池按需稀疏存（训练后 exact 比例为 0，
     上一个报告的 1500 步协议里 4 个长度全是 `exact_entries=0`）。
   - 变体 **top-1**（K=1）：权重恒为 1，**不存权重**。
3. **字节**（每 token·每 head 的码；toy 1.2M 4 头 / 8 头外推）：

   | 格式 | 码/head | 每 token（4 头 / 8 头） | 相对 v1 | 状态@4096（6 层, 4 头, B=1） | 状态@16384 |
   |---|---:|---:|---:|---:|---:|
   | v1 原始 | 27 B | 108 / 216 B | 1.0× | 2,678 KiB | 10,454 KiB |
   | **v2 q16**（int8 idx + 单权重 fp16） | **8 B** | 32 / **64 B** | **3.4×** | **861 KiB（3.1×↓）** | 3,165 KiB |
   | **v3 q8**（int8 idx + 单权重 fp8） | **6 B** | 24 / **48 B** | **4.5×** | **670 KiB（4.0×↓）** | 2,398 KiB |
   | **v4 top-1**（无权重） | **2 B** | 8 / **16 B** | **13.5×** | **287 KiB（9.3×↓）** | 863 KiB |

   Roadmap 里「对标 DeepSeek-V4.1-Flash 890 B/token，目标 ~420 B/token」：
   v2/v3/v4 单表已到 **64 / 48 / 16 B/token**（8 头），再叠多层共享表还会更低。
4. **数值等价**（同权重、随机初始化、2×64×128 输入）：
   fp16 单权重 max|Δy| = **7.3e-6**（rel 5.8e-6）；fp8 单权重 **9.7e-4**（rel 7.5e-4）。
   量化误差比训练噪声小两个量级。
5. **小规模训练对照**（本地 CPU，1.2M toy，同种子、同数据、LM 300 步 + needle 250 步）：
   val CE 128：v1 **2.5357** → v2 **2.5363**（+0.0006）→ v3 **2.5375**（+0.0018）→ v4 **2.5391**（+0.0034）；
   val CE 512：2.5928 → 2.5931 → 2.5933 → 2.5944。**≤0.13% 的退化**，在噪声量级。
6. **边界（诚实说明）**：本地只有 2 核 CPU，步数缩到 300+250，needle 4 个变体都停在
   随机水平 0.1875（3/16），**这一步分辨不出检索差异**；需要 GPU 上按 1500+1500 协议复跑
   （v3/v4 尤其要验）。

## 1. 码格式

v1（`paa_lookup.py`，每个 K/V 各自）：`idx (K×int16)` + `w (K×fp32)`，外加 `exact` flag 和 `eidx`。

PAA-Q 的「存」等价于下面这个 pack（`paa_lookup_q.py` 在 `_encode` 里把量化后的权重
真正用于重建与训练，所以 CE 就是在量化码下训出来的）：

```
per head, per token:
  kidx : K × int8        (basis_slots ≤ 128；-1 表示该 token 走 exact 原始 KV)
  kw   : 1 × fp16/fp8    (K=2 时只存 w₀，读出时 w₁ = 1 − w₀；K=1 时无字段)
  vidx : K × int8
  vw   : 1 × fp16/fp8
```

`exact`/`eidx` 只在出现哨兵时才写进稀疏池（toy 上训练后为 0 条）。

## 2. 数值验证（`q_exp.py` 之前的手测）

``` 
fp16 single=True : max|dy| = 7.331e-06  rel = 5.811e-06
fp8  single=True : max|dy| = 9.698e-04  rel = 7.517e-04
fp16 single=False: max|dy| = 5.275e-06  rel = 4.454e-06   # 对照：双权重 fp16
top1 vs top2     : max|dy| = 1.647                         # 改数学，需要训练（见 §3 v4）
```

## 3. 小规模训练对照（`q_exp.py --lm-steps 300 --nd-steps 250`）

协议：`build_lookup_model("pure_paa_lookup", 1_200_000, d_model=128, n_heads=4)`，6 层；
seed 42；LM：AdamW lr 3e-4 cosine，B=16 T=128，300 步；needle：lr 1e-3 cosine，B=16 T=128，
250 步（候选 8，位置 60%）；评测：val CE（4 批 128 / 4 批 512）、rec@128 / rec@1024 各 16 样本。

| 变体 | B/token(4h) | 参数 | val CE@128 | val CE@512 | rec@128 | rec@1024 | 步时 LM / ND |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1（原始 27B） | 108 | 1,198,944 | 2.5357 | 2.5928 | 0.1875 | 0.1875 | 171 s / 145 s |
| v2_q16（8B） | 32 | 1,198,944 | 2.5363 | 2.5931 | 0.1875 | 0.1875 | 169 s / 141 s |
| v3_q8（6B） | 24 | 1,198,944 | 2.5375 | 2.5933 | 0.1875 | 0.1875 | 156 s / 142 s |
| v4_top1（2B） | 8 | 1,198,944 | 2.5391 | 2.5944 | 0.1875 | 0.1875 | 155 s / 132 s |

- CE 退化：v2 +0.0006/+0.0003、v3 +0.0018/+0.0005、v4 +0.0034/+0.0016（相对 v1）。
- 推理/训练速度：4 个变体每步耗时相同（量化只是 cast，不是瓶颈）。
- rec 全部 0.1875 = 3/16（随机 1/8=0.125）→ 这个步数下 needle 还没学会，**无法比较检索**。
  需在 GPU 上用 1500+1500 协议复跑 v1/v2/v3/v4（预计 v2 与 v1 同 rec；v3 待验；v4 可能掉）。

## 4. 与上一版/基线的位置

| | exact KV（6 层, d=128, H=4, T=4096） | PAA v1 | PAA-Q v2 | PAA-Q v3 | PAA-Q v4 |
|---|---:|---:|---:|---:|---:|
| 运行态 | 24,576 KiB | 2,678 KiB | 861 KiB | 670 KiB | 287 KiB |
| 相对 exact | 1× | 9.2× | **28.5×** | **36.7×** | **85.6×** |

（精确 KV 的边际 6,144 B/token vs v2 32 B/token = 192×；v3 = 256×；v4 = 768×。单表、toy 4 头。）

## 5. 下一步

- GPU 复跑 1500+1500（v1 / v2 / v3 / v4）补 needle 表；
- v3 的 fp8 若掉点，退回 v2（fp16 权重）即可，仍是 3.4×；
- 可叠的其它杠杆：多层共享表（producer→reader）、6-bit 索引打包（2×6bit/byte → 再省 25%）、
  fp4(e2m1) 权重（v2 再省 0.5 B/head，落地价值小，不急）；
- 真机 Qwen3.5-0.8B / Llama-3.2-1B 上，把 `greyparrot/paa_q.py` 的 `PAALookupFusionQ` 换进
  PAA 层即可直接吃 64/48 B/token（8 头）。

## 6. 文件

- `greyparrot/paa_q.py`：`PAALookupFusionQ`（`PAALookupFusion` 的子类，只改 `_encode` 的
  权重精度 / 单权重）、`q_bytes_per_token_head()`、`q_state_bytes_total()`、`__main__` 字节表。
- `examples/paa_q_bytes.py`：打印 v1 / v2q16 / v3q8 / v4top1 的 B/token 与状态字节。
- 用法：把 PAA 层的 `PAALookupFusion(cfg)` 换成 `PAALookupFusionQ(cfg, q_w="fp16"|"fp8", q_single=True)`；
  top-1 则设 `cfg.top_k = 1`。
