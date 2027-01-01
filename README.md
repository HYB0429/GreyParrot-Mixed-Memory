# GreyParrot: A Mixed-Memory Sparse Architecture

**GreyParrot (灰鹦鹉)** — replace Transformer attention with **pointer-addressed lookup KV** +
**O(1) recurrent low-rank memory**: single-layer KV compression **9.5×**, replacing 3 layers cuts the
whole-model KV cache @16384 by **1.36×**, and the pure sparse configuration is asymptotically **~9×**
(analytical estimate).

> **Models**: `GreyQwen-3.5-0.8B` · `GreyLlama-3.2-1B`
> **License**: `MITNC-1.0` — MIT + NO CLAUDE License (see [LICENSE](LICENSE)) · [中文版 README](README.zh-CN.md)

---

## 1. Components

| Component | Full name | Role |
|---|---|---|
| **PAA** | **Pointer-Addressed Attention** (associative memory) | Attention addressed by *pointers*: the last W tokens are attended exactly; older KV is stored only as pointer codes (top-k slot indices + weights) and reconstructed by table lookup at read time |
| **RKMv2** | **Recurrent Key Memory v2** | Multi-scale low-rank recurrent state S (M=4 timescales × H heads × R×rv): O(1) state, per-token KV = 0, chunkwise-matmul parallel training |
| **AttnEngram** | **Attention Engram** | **Core component**: a learnable compressed table inside the attention KV path (shared basis + sparse pointer codes + exact fallback); supports cross-layer sharing (producer → readers) |

```
GreyParrot layer (replaced token mixer)
 ┌─────────────────────────────────────────────────────────────────────┐
 │  x ──ln1──► [ PAA · Pointer-Addressed Attention ]  ──►  residual  ◄─┤
 │              ├─ last W=64 tokens: exact KV (window)                  │
 │              └─ older tokens: AttnEngram lookup                      │
 │                   encode: top-k pointer codes (kidx/kwgt) + exact fallback │
 │                   read:   K̂ = Σ w_j · basis[idx_j]  ← no K/V vectors stored │
 │                                                                      │
 │  x ──ln1──► [ RKMv2 · Recurrent Key Memory v2 ]   ──►  residual  ◄─┤
 │              S_t = a_t ⊙ S_{t−1} + k_t ⊗ (w_t ⊙ v_t)   O(1) state    │
 │              y_t = q_tᵀ S_t      (chunkwise matmul scan)             │
 │                                                                      │
 │  h = x + mixer(ln1(x)) ;  h = h + MLP(ln2(h))                        │
 └─────────────────────────────────────────────────────────────────────┘
```

### 1.1 AttnEngram (core component)

- **Store codes, not vectors**: per token per head it keeps only a **25 B pointer code**
  (top-2 slot int16 + fp32 weights, for K and V) + a **2 B pool index**, versus 256 B for exact fp32 KV
  → **≈ 9.5×** smaller (T=4096: **(single layer) 4.0 → 0.43 MiB**, 6-layer total 24.6 → 2.7 MiB).
- **Lookup at read time**: `K̂ = Σ_j w_j · basis[idx_j]`; attention logits use the reconstructed K̂ / V̂ —
  bit-equivalent to the dense cache (max|Δ| = 0).
- **Exact fallback**: raw k/v are stored in a sparse exact pool only when the reconstruction error
  exceeds the threshold (0% at T=4096 after training).
- **Cross-layer sharing**: one producer layer writes the table; several reader layers share the same
  KV table (each carrying only `q_proj` + `out`). No quality loss (CE slightly better); KV scales with
  the number of *tables*, not layers.
- **PQ codec variant (AttnEngram-PQ)**: `greyparrot/paa_pq.py` replaces the encoder with product
  quantisation (learnable K/V codebooks, per-subspace nearest neighbour, optional residual stages and
  k-means codebook init) — **19 B per token per head** (G=8, stages=1; −30% vs. the 27 B original)
  with lower reconstruction error; see [docs/PAA_PQ.md](docs/PAA_PQ.md).
- **DeepSeek Engram side (static N-gram memory)**: `greyparrot/engram.py` implements the paper's
  module faithfully — compressed vocab, multi-head multiplicative-XOR suffix n-gram hashing over
  prime-sized tables (layer-specific multipliers, deterministic + prefetchable), multi-head embedding,
  context-aware gate `σ(RMSNorm(h)·RMSNorm(W_K e)/√d)`, shared `W_V` / branch-specific `W_K` (mHC
  branches), depthwise causal short conv (`w=4`, dilation=N, zero-init) and the paper's optimizer
  grouping (embedding lr×5, no weight decay).
- **AttnEngram-EA (Engram-augmented AttnEngram)**: `greyparrot/paa_engram.py` joins the two memory
  kinds — static N-gram lookup (residual stream like DeepSeek Engram, or as a per-position KV slot
  competing in the same attention softmax) + dynamic KV codebook (AttnEngram-PQ). See
  [docs/ENGRAM.md](docs/ENGRAM.md).
- **AttnEngram-LUT (lookup-table version — the Engram idea itself)**: `greyparrot/paa_lut.py` replaces
  the quantised code+codebook with **hash-addressed lookup**: `addr = hash(suffix n-gram) mod M` (prime,
  per-layer multipliers, deterministic / prefetchable) → `K_j = E_K[addr]`, `V_j = E_V[addr]` from a
  learnable `(M × H × dh)` KV table. History KV state = **0 bytes** (only 4 B/token addresses, or 0
  if recomputed) vs 152 B/token for PQ; no reconstruction error; table capacity scales linearly; sparse
  per-row gradient updates. See [docs/PAA_LUT.md](docs/PAA_LUT.md).
- **AttnEngram-Hybrid (LUT + PQ, gated mixing)**: `greyparrot/paa_hybrid.py` combines both memory
  channels — the LUT table acts as a coarse prior / free codebook and PQ codes what it misses:
  - `residual_add`: `K̂ = E_K[addr] + PQ(k − E_K[addr])` (table as coarse codebook, PQ codes the residual);
  - `kv_gate`: learnable per-head/per-channel gate interpolating history KV between PQ code and LUT row;
  - `attn_resid`: two softmax branches (dynamic PQ history vs. static LUT history) mixed by a
    **per-token gate conditioned on the query and the dynamic attention output**
    `y = y_dyn + g·(y_stat − y_dyn)`.
  Costs 4 B/token more than PQ for the addresses (42 B/token for G=8, 2 heads). Bounded/exact
  semantics unchanged; tests + long-range probe in [docs/PAA_HYBRID.md](docs/PAA_HYBRID.md).

### 1.2 PAA (Pointer-Addressed Attention, associative memory)

PAA puts the **exact local window** and the **AttnEngram pointer lookup** into a single attention read:

```
[j ≤ t]   logits = q_t·k_j     if t−W < j ≤ t      (inside window: raw k, exact)
          logits = q_t·K̂_j     if j ≤ t−W         (outside window: reconstructed by pointer lookup)
att = softmax(logits);  y = Σ α_j v_j  (v inside window; V̂ outside)
```

- At read time `q_t` performs content addressing over the pointer table → associative memory.
- Writes happen only when a token leaves the window (read-before-write) → strict causality
  (causal max diff = 0).
- Controlled comparison with DeepSeek-V4.1-Flash CSA2 (same layers, same protocol):
  - CSA2-lite: window + channel-wise softmax-pooling compression (ratio 4) + indexer top-k + sink,
    512 B/token/table;
  - PAA / AttnEngram: window + top-k pointer-code lookup, **216 B/token/table** (8 heads), ≈ 2.4× smaller;
    with the **PAA-Q** code format (`greyparrot/paa_q.py`: int8 slot index + single fp16/fp8 weight)
    it drops to **64 / 48 B/token/table** (K=1 index-only = 16 B but hurts retrieval), see [docs/PAA_Q.md](docs/PAA_Q.md);
  - Both show the same rule: the table must go into full-attention layers — putting it into O(1) linear
    layers makes KV *worse*.

### 1.3 RKMv2 (Recurrent Key Memory v2)

```
S_t = a_t ⊙ S_{t−1} + k_t ⊗ (w_t ⊙ v_t)          a_t = exp(log_a_t) ∈ (0,1)^{B×T×H×M}
y_t = q_tᵀ S_t
S ∈ ℝ^{B×M×H×R×rv}      (M=4 timescales, H=8 heads, R=16, rv=16)
```

- Per-layer state: M·H·R·rv·4B = **32 KiB** (O(1), independent of T); per-token KV = 0.
- RoPE on q/k rank pairs; phase rotation on the read (relative phase).
- Auxiliary losses: `reg_orth` (write orthogonality), `mode_band` (mode balance).
- Training paths: `loop` / `affine` (Hillis–Steele prefix scan) / **`matmul` (chunkwise dual, default)**:

```
chunk C=128, G_t = cumsum(log_a)
decay[t,s] = exp(G_t − G_s)  (s ≤ t)
within = ((q · k_sᵀ · w_s) ⊙ decay) · v        +  exp(G_t) · q · S_{t0}
S_next = exp(G_last)·S + Σ_s exp(G_last−G_s) k_s w_s v_sᵀ
```

- Per-layer training step (B=16 T=128 GPU): loop 131–174 ms → matmul(128) **19.2–19.7 ms (6.8–8.8×)**
  for the 1.2M config, **6.6–12.8×** for 6M; prefill T=4096: 14–19 ms (affine 33 ms).
- Bit-equivalent to the loop reference (output ≤ 6.9e-7, state ≤ 4.1e-6, grad max_rel ≤ 2.4e-6, causal 0).

### 1.4 Replacement protocol

1. Replace only the token mixer of a few selected layers with PAA or RKMv2; freeze everything else
   (embedding / RMSNorm / MLP / lm_head).
2. **Zero-init the output projection** of each replaced mixer ⇒ at step 0 it is a residual identity.
3. Train only the mixer parameters (AdamW lr 3e-4 cosine, 300 steps, B=2 T=512).
4. Evaluation: val CE (4 / 6 batches, same seed) + needle-in-haystack (24 candidates, T=512→4096);
   KV = runtime state bytes (untouched GQA KV + tables + RKMv2 states).

---

## 2. Models

| Model | Base | Replaced layers | Weights |
|---|---|---|---|
| **GreyQwen-3.5-0.8B** | `Qwen/Qwen3.5-0.8B-Base` (24 layers: 18 linear + 6 full) | layers 21,22 GatedDeltaNet → **RKMv2**; layer 23 full-attn → **PAA** (local W=64 + AttnEngram) | [`weights/GreyQwen-3.5-0.8B_mixers.pt`](weights/GreyQwen-3.5-0.8B_mixers.pt) (12.8 MB) |
| **GreyLlama-3.2-1B** | `meta-llama/Llama-3.2-1B` (16 full-attn layers) | layers 13,14 → **RKMv2**; layer 15 → **PAA** | [`weights/GreyLlama-3.2-1B_mixers.pt`](weights/GreyLlama-3.2-1B_mixers.pt) (42.3 MB) |

### Results at a glance

**GreyQwen-3.5-0.8B** (GreyParrot-v4, Qwen3.5 tokenizer, T=512, 300 steps mixer-only)
| Metric | Qwen3.5-0.8B-Base | GreyQwen-3.5-0.8B |
|---|---:|---:|
| val CE@300 (4 / 6 batches) | 3.334 / 3.273 | **3.207 / 3.131** |
| needle 512/1024/2048/4096 | 8/8 ×4 | **8/8 ×4** |
| KV @4096 / @16384 | 67.3 / 211.3 MiB | **58.5 / 181.0 MiB** |

**GreyLlama-3.2-1B** (GreyParrot-v4, Llama-3 tokenizer, T=512, 300 steps)
| Metric | Llama-3.2-1B | GreyLlama-3.2-1B |
|---|---:|---:|
| val CE@300 (4 / 6 batches) | 2.510 / 2.688 | 3.086 / 3.174 *（not recovered in 300 steps）* |
| needle 512/1024/2048/4096 | 8/8 ×4 | 8/8 · 8/8 · 7/8 · 7/8 |
| KV @4096 / @16384 | 128.0 / 512.0 MiB | **105.9 / 420.4 MiB** |

DeepSeek-Coder-1.3B-Instruct: last 8 layers (16–23) replaced by CSA2-lite / RKMv2 / PAA / RKMv2×7+PAA (300 steps, wikitext-2): all four land at full-val CE +0.29–0.33 over base, KV 0.67–0.70×, forced-choice needle 84–91% kept — see [docs/RESULTS.md](docs/RESULTS.md) §6.

More ablations (PAA 1–6 layers, RKMv2 over 3–18 layers, shared KV tables, CSA2 controls, the strict
1.2M equal-parameter harness, DeepSeek-V4.1 architecture extrapolation) are in [docs/RESULTS.md](docs/RESULTS.md);
architecture details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (Chinese).

---

## 3. Quick start

```python
import torch
from greyparrot import load_greyqwen35_partial   # or load_greyllama_partial

# 1) base model + replaced layers (HF id by default; GREYQWEN_BASE can point to a local path)
model = load_greyqwen35_partial({21: "rkm", 22: "rkm", 23: "paa"})

# 2) load the released mixer weights
ck = torch.load("weights/GreyQwen-3.5-0.8B_mixers.pt", map_location="cpu")
print(ck["spec"], ck["step"])            # {21: 'rkm', 22: 'rkm', 23: 'paa'} 300
model.load_mixers_state_dict(ck["mixers"])   # only the replaced mixers; everything else = base

model = model.cuda().eval()
h, aux = model(torch.tensor([[1, 2, 3, 4]]).cuda())   # hidden states (use lm_head for loss)
```

Full runnable scripts: `examples/load_greyqwen35.py`, `examples/load_greyllama32.py`.

### Weight format

`weights/*.pt` = `torch.save({"step": 300, "mixers": {layer_idx: state_dict}, "spec": {layer_idx: "rkm"|"paa"|...}})`
- `rkm` layers: `RKMv2` (`greyparrot/rkm.py`)
- `paa` layers: `PAALookupFusion` (`greyparrot/paa.py`, i.e. PAA + AttnEngram)
- `paapq` layers: `AttnEngramPQ` (`greyparrot/paa_pq.py`, product-quantised AttnEngram; spec `paa1pq` / `paa3pq` / `rkmpq`)
- Lookup-table layers: `AttnEngramLUT` (`greyparrot/paa_lut.py`) — hash-addressed KV table, no quantised codes
- Hybrid layers: `AttnEngramHybrid` (`greyparrot/paa_hybrid.py`) — LUT + PQ combined (residual / kv_gate / attention-residual gate)
- Engram modules: `EngramBranch` / `CompressedVocab` / `NgramHasher` (`greyparrot/engram.py`) and
  `AttnEngramEA` (`greyparrot/paa_engram.py`); `AttnEngramPQ.forward/step` accept an optional
  `mem_kv=(mk, mv)` per-position memory slot (backward compatible, `None` by default)
- Combine with the original base model; all non-replaced layers keep pretrained weights.

---

## 4. Repository layout

```
GreyParrot-Mixed-Memory/
├─ README.md                      # English (this file)
├─ README.zh-CN.md                # 中文版
├─ LICENSE                        # MITNC-1.0 = MIT + NO CLAUDE License
├─ docs/
│   ├─ ARCHITECTURE.md            # PAA / RKMv2 / AttnEngram details (Chinese)
│   ├─ PAA_Q.md                   # PAA-Q code format: 27 → 8 / 6 / 2 B/head (Chinese)
│   ├─ PAA_PQ.md                  # AttnEngram-PQ: product-quantised codebook (19 B/head, learnable + k-means)
│   ├─ ENGRAM.md                  # DeepSeek Engram faithful module + AttnEngram-EA (static N-gram + dynamic KV)
│   ├─ PAA_LUT.md                 # AttnEngram-LUT: hash-addressed lookup KV table (0 B history KV)
│   ├─ PAA_HYBRID.md              # AttnEngram-Hybrid: LUT + PQ combined, gated mixing (attn-residual gate)
│   ├─ LONG_RETRIEVAL.md          # Long-range retrieval probe: accuracy vs distance, state bytes, latency
│   └─ RESULTS.md                 # all experimental tables (Chinese)
├─ greyparrot/
│   ├─ paa.py                     # PAA = Pointer-Addressed Attention (AttnEngram lookup KV)
│   ├─ paa_shared.py              # shared AttnEngram tables (producer → reader)
│   ├─ paa_q.py                   # PAA-Q: int8 index + single fp16/fp8 weight (+ K=1) code format
│   ├─ paa_pq.py                  # AttnEngram-PQ: product-quantised codebooks, k-means init, streaming step
│   ├─ engram.py                  # DeepSeek Engram: compressed vocab, n-gram hash, gate, short conv
│   ├─ paa_engram.py              # AttnEngram-EA: static N-gram + dynamic KV codebook (residual/attn/both)
│   ├─ paa_lut.py                 # AttnEngram-LUT: hash-addressed KV lookup table (Engram idea)
│   ├─ paa_hybrid.py              # AttnEngram-Hybrid: LUT + PQ (residual code / KV gate / attention-residual gate)
│   ├─ rkm.py                     # RKMv2 = Recurrent Key Memory v2 (chunk-parallel)
│   ├─ csa2_lite.py               # control baseline: CSA2-lite
│   ├─ qwen35_replace.py          # Qwen3.5-0.8B partial replacement (PartialModel, SPECS)
│   └─ llama32_replace.py         # Llama-3.2-1B partial replacement
├─ models/
│   ├─ GreyQwen-3.5-0.8B.md
│   └─ GreyLlama-3.2-1B.md
├─ weights/
│   ├─ GreyQwen-3.5-0.8B_mixers.pt
│   └─ GreyLlama-3.2-1B_mixers.pt
└─ examples/
    ├─ load_greyqwen35.py
    └─ load_greyllama32.py
```

## 5. License

**MITNC-1.0** — MIT + NO CLAUDE License: grants MIT-equivalent rights (use, modify, redistribute,
including commercial) to everyone **except Anthropic and its affiliates** (Claude, Claude Code,
ClaudeBot, etc.), which receive no rights; derivative works must retain this exclusion clause.
See [LICENSE](LICENSE) for the canonical text (from the-shop/mitnc).

The base models (Qwen3.5-0.8B-Base, Llama-3.2-1B) remain under their original licenses;
this repository is not affiliated with Alibaba or Meta.

## 6. Roadmap

- [ ] Long-training convergence: Qwen side rkm12/rkm18 × 900–3000 steps; Llama side paa1/paa3s/mix3 × 900/1500 steps
- [x] PAA code-format quantisation (PAA-Q): int8 slot index + single fp16/fp8 weight → 216 → **64 / 48 B/token/table** (8 heads). GPU 1.2M 1500+1500 re-check: v2 valCE +0.001, rec 1.00/1.00/0.81/0.92; v3 valCE +0.010, rec 1.00×4; K=1 (16 B) hurts retrieval (rec 0.63–0.77) — [docs/PAA_Q.md](docs/PAA_Q.md)
- [ ] PAA codebook FP4 quantisation: push below 48 B/token/table (fp4 weights / 6-bit index packing) and re-check needle / CE on GPU
- [ ] Cross-layer shared tables + intra-layer grouped head-index sharing (64-head direction)
- [ ] GreyParrot-0.8B pretraining from scratch (pure sparse, long-retrieval data mixed into pretraining)

## 7. Lineage & Related Work

- **DeepSeek Engram** (arXiv:2601.07372) — direct origin of the lookup-table idea (conditional memory axis); PAA extends it from static n-gram memory to in-context KV, and `engram.py` / `paa_engram.py` implement the paper's module and its combination with AttnEngram
- **Memorizing Transformers** (ICLR 2022) / kNN-LM — non-parametric lookup memory over past KV
- **DeepSeek CSA2** (arXiv:2609.19969, V4.1-Flash) — representative of the selection route; `csa2_lite.py` is our controlled re-implementation
- **NSA / MoBA / DSA / MSA** — the parallel line of content-adaptive sparse attention
- **GatedDeltaNet (Qwen3.5)** — the linear-attention layer that RKMv2 replaces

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

## 9. PAA 1.2, PAA-W, and RKMv3 extensions (2026-12-29)

Additional research and optimized modules are now included without changing the original base PAA modules:

- PAA 1.2 Core, Triton prefill/decode fusion, and custom backward: `greyparrot/paa_v12*.py`;
- PAA-W with separate exact and code windows, fused training backward, and fixed ring state: `greyparrot/paa_w*.py`;
- Fixed-state CUDA Graph decoding for PAA-W and RKM: `greyparrot/paa_rkm_graph.py`;
- Exact RKMv3 delta scan, single-token decode, gamma learning from zero, and checkpoint path synchronization: `greyparrot/rkm3.py`;
- KeyBridge, landmark subquadratic prototypes, and streaming PAA-L: `keybridge.py`, `paa_subquadratic.py`, `paa_linear_stream.py`.

Recent measured results in the specified small-model protocols: two-seed PAA-W+RKM val CE **7.68128** versus **7.67786** for full PAA+RKM; PAA-W module fwd+bwd speedup **24.58×** at T=4096 but **1.252×** for the full small model; latest 1M bf16 prefill **1.82s / 5.06GiB**. These results are protocol-specific and are not general model-scale claims.

Full report: [docs/PAA_RKM_FULL_ENHANCE.md](docs/PAA_RKM_FULL_ENHANCE.md) (Chinese). Tests: `tests/paa_rkm/`; research scripts: `research/paa_rkm/`; measured JSON files: `results/paa_rkm_20261229/`. Checkpoints and training data are not committed.

## 10. RKM fast scan and Qwen3.5-0.8B PAA study (2026-12-31)

- `greyparrot/rkm_fast.py`: `RKMv2Fast` / `RKMv3Fast`. The additive (γ=0) path runs a
  fully vectorized Hillis-Steele prefix scan over chunks (no Python loop over T); the Δ path
  keeps cached triangular masks with `delta_solver='exact'` (`(I+γL)U=rhs`) or `'neumann2'`;
  `RKMv3Fast.step` adds the missing v3 single-token decode and fuses 7 projections into one GEMM.
  RTX 2080 Ti (batch 1): T=8192 **97.7 ms → 3.2 ms (30.3×)**; output/state maxdiff ~1e-6,
  gradient maxdiff 3.7e-9. Two fixes: tail padding no longer zeroes the final state, and the γ
  gate uses a straight-through clamp so γ can actually learn from 0 (plain `torch.clamp` has zero
  gradient at the boundary, freezing γ at its 0 init).
- Qwen3.5-0.8B PAA experiments (codebook-only training, LoRA+codebook joint training, K/V
  reconstruction diagnostics, k-means / residual-VQ / PQ encoding comparison, exact-window hybrid):
  val CE gap to the frozen base drops from **+2.33 → +0.22**; the bottleneck is codebook capacity
  (64 slots × top-4, relative K error 0.74–0.83 with near-uniform slot entropy), and PQ 8×256
  (8 B/vector, down from 24 B) cuts relative error by another ~0.1.

Full report: [docs/QWEN35_PAA_0_8B.md](docs/QWEN35_PAA_0_8B.md); scripts: `research/qwen35_paa_0_8b/`;
summary JSON: `results/paa_rkm_20261231/qwen35_paa_0_8b_summary.json`; test: `tests/paa_rkm/test_rkm_fast.py`.
