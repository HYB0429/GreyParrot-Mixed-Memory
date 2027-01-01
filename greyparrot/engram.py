# -*- coding: utf-8 -*-
"""DeepSeek Engram 的忠实模块化实现（条件记忆 / 可扩展查找）。

对应论文《Conditional Memory via Scalable Lookup: A New Axis of Sparsity
for Large Language Models》(arXiv:2601.07372) 与官方参考实现
``deepseek-ai/Engram/engram_demo_v1.py``，包含五个部件：

1. **词表压缩**（:class:`CompressedVocab`）：用 NFKC/NFD + 去重音 + 小写 +
   空白折叠的规范化文本，把语义等价的 token 折叠为同一个规范 ID（满射
   ``P: V → V'``），压缩后词表约缩 20%+。
2. **后缀 N-gram 多头哈希**（:class:`NgramHasher`）：对 n = 2..N 阶后缀
   n-gram 用层专属奇乘子做 multiplicative-XOR 哈希，每个 (n, 头) 一张
   素数行数的表（全局去重、互不相同），得到确定性 O(1) 索引。
3. **多头嵌入表**（:class:`MultiHeadEmbedding`）：所有 (n, 头) 表拼成一张
   大 ``nn.Embedding``（偏移寻址），查完拼成记忆向量 ``e_t``。
4. **上下文感知门控**（:class:`EngramBranch`）：以当前隐状态 ``h_t`` 为
   query、``W_K e_t`` 为 key，做 RMSNorm 后点积 / √d → 带符号平方根 →
   sigmoid 得门控标量 α_t；value 是共享的 ``W_V e_t``；支持 M 条并行分支
   （mHC 场景：共享一张表与 W_V，各分支独立的 W_K 与门控）。
5. **深度可分离因果短卷积**（:class:`ShortConv`）：对门控后的 value 做
   kernel_size=4、dilation=N 的 depthwise 因果卷积，SiLU 后残差相加；
   卷积核零初始化，训练起点是恒等映射。

另外实现了论文的效率要点：哈希索引只依赖 token id，因此可以在前向之前
**确定性预取**（:meth:`NgramHasher.prefetch`）；:m:`.EngramBranch.param_groups`
给出论文的优化器分组（嵌入表 lr×5、无 weight decay）。

本模块不依赖 transformers / sympy：词表压缩可自行传入 ``token_texts``，
素数表大小内置判断。

用法：
    cfg = EngramConfig(vocab_size=1024, hidden_size=128, branches=2,
                       max_ngram_size=3, n_heads_per_ngram=8,
                       embed_dim_per_ngram=64, layer_id=1)
    engram = EngramBranch(cfg)
    y = engram(hidden, input_ids)      # hidden (B,T,M,D) 或 (B,T,D); y (B,T,M,D)
    y, mem = engram(hidden, input_ids, return_mem=True)  # mem: 门控后 value 分支均值

    # 流式（单 token，与整段 forward 数值一致）
    st = engram.init_state(B, device=hidden.device)
    y_t, st, mem_t = engram.step(hidden[:, t], input_ids[:, t], st)
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
@dataclass
class EngramConfig:
    """DeepSeek Engram 模块超参（默认值对应论文 12 层 / 3B 消融的小规模版）。"""
    vocab_size: int = 1024            # 原始词表大小（构建哈希表素数用）
    hidden_size: int = 128            # 主干隐状态维 d
    branches: int = 1                 # 并行分支数 M（mHC 取 4；单流取 1）
    max_ngram_size: int = 3           # 最大阶 N（阶数 2..N）
    n_heads_per_ngram: int = 8        # 每阶哈希头数 K
    embed_dim_per_ngram: int = 64     # 每阶记忆向量维（须被 K 整除）
    table_rows_per_head: int = 0      # 每个 (n,头) 表的基准行数；0 = 5*vocab（论文每头 5×词表）
    layer_id: int = 0                 # 层号（决定哈希乘子；层间哈希独立）
    kernel_size: int = 4              # 短卷积核大小 w
    dilation: int = 0                 # 短卷积膨胀率；0 = max_ngram_size
    pad_id: int = 0                   # 左侧补齐用的 token id
    seed: int = 0                     # 哈希乘子随机种子
    use_short_conv: bool = True
    gate_norm: str = "signed_sqrt"    # "signed_sqrt"（官方 demo）| "plain"（论文公式）


# ----------------------------------------------------------------------------
# 词表压缩
# ----------------------------------------------------------------------------
_SPACE_RE = re.compile(r"[ \t\r\n]+")


def normalize_token_text(text: str) -> str:
    """论文的 tokenizer 规范化：NFKC→NFD→去重音→小写→空白折叠→去首尾空白。

    与官方 demo 的 normalizers.Sequence 等价；空串返回空串。
    单个空格的 token 保留为单个空格（官方用 sentinel 保护）。
    """
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = _SPACE_RE.sub(" ", s)
    if s == " ":
        return " "
    return s.strip()


class CompressedVocab:
    """词表规范化投影 P: V → V'（满射）。

    - ``CompressedVocab.identity(n)``：恒等映射（测试 / 无 tokenizer 时用）；
    - ``CompressedVocab.from_token_texts(texts)``：按 ``normalize_token_text``
      合并等价 token（官方做法；replace('\\ufffd') / 解码失败的 token 保留原样）。

    属性：
        lookup: list[int]  原始 id → 规范 id
        num_new_token: int 压缩后词表大小 V'
    """

    def __init__(self, lookup, num_new_token: int):
        assert len(lookup) > 0
        self.lookup = [int(x) for x in lookup]
        self.num_new_token = int(num_new_token)
        self._lookup_t = None

    @classmethod
    def identity(cls, n: int) -> "CompressedVocab":
        return cls(list(range(n)), n)

    @classmethod
    def from_token_texts(cls, texts) -> "CompressedVocab":
        key2new: dict[str, int] = {}
        lookup: list[int] = []
        for tid, text in enumerate(texts):
            if "\ufffd" in text:
                key = ("raw", text)
            else:
                norm = normalize_token_text(text)
                key = ("norm", norm if norm else text)
            nid = key2new.get(key)
            if nid is None:
                nid = len(key2new)
                key2new[key] = nid
            lookup.append(nid)
        return cls(lookup, len(key2new))

    def lookup_tensor(self) -> torch.Tensor:
        if self._lookup_t is None:
            self._lookup_t = torch.tensor(self.lookup, dtype=torch.long)
        return self._lookup_t

    def compress(self, input_ids):
        """接受 list / np.ndarray / torch.Tensor；负 id 保持原样（官方 pos_mask）。"""
        if isinstance(input_ids, torch.Tensor):
            ids = input_ids.to(dtype=torch.long)
            out = ids.clone()
            mask = ids >= 0
            if mask.any():
                lut = self.lookup_tensor().to(ids.device)
                out[mask] = lut[ids[mask]]
            return out
        arr = np.asarray(input_ids, dtype=np.int64).copy()
        mask = arr >= 0
        if mask.any():
            arr[mask] = self.lookup_tensor().numpy()[arr[mask]]
        return arr

    def __len__(self):
        return self.num_new_token


# ----------------------------------------------------------------------------
# 素数 / 哈希
# ----------------------------------------------------------------------------
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def _next_unseen_prime(start: int, seen: set) -> int:
    c = max(2, int(start))
    while True:
        if c not in seen and _is_prime(c):
            return c
        c += 1


class NgramHasher(nn.Module):
    """后缀 n-gram 的确定性多头乘法-XOR 哈希（论文 §2.2）。

    对第 t 个位置、阶数 n∈[2, N]、头 j∈[0, K)：
        g_{t,n} = (x_{t-n+1}, …, x_t)          （越界补 pad_id）
        mix    = ⊕_{k=0}^{n-1} (x_{t-k} · m_k)  （⊕ 为按位异或，m_k 为奇数乘子）
        idx    = mix mod M_{n,j}                （M_{n,j} 为素数、全局互不相同）

    乘子是层专属的：m ~ Uniform(奇数, [1, 2·floor(2^63/(2·V'))))，
    种子由 (seed, layer_id) 决定；因此不同层/不同头的哈希彼此独立。
    索引只依赖 token id 序列，与隐状态无关 → 可提前预取（:meth:`prefetch`）。
    """

    def __init__(self, cfg: EngramConfig, vocab_size: int, pad_id: int):
        super().__init__()
        N = int(cfg.max_ngram_size)
        K = int(cfg.n_heads_per_ngram)
        assert N >= 2, "max_ngram_size 须 ≥ 2"
        assert K >= 1
        self.N = N
        self.K = K
        self.n_heads_total = (N - 1) * K
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        if self.pad_id < 0 or self.pad_id >= self.vocab_size:
            raise ValueError(f"pad_id={self.pad_id} 越界（压缩后词表 {self.vocab_size}）")

        # 每 (n, 头) 的素数表大小（全局互不相同，且都与词表规模同阶）
        rows = int(cfg.table_rows_per_head) or max(16, 5 * self.vocab_size)
        seen: set = set()
        sizes = []
        for n in range(2, N + 1):
            cur = rows - 1
            for _ in range(K):
                p = _next_unseen_prime(cur, seen)
                seen.add(p)
                sizes.append(p)
                cur = p
        self.register_buffer("table_sizes", torch.tensor(sizes, dtype=torch.long),
                             persistent=False)

        # 层专属奇数乘子
        max_long = np.iinfo(np.int64).max
        max_mult = max(1, max_long // max(1, self.vocab_size))
        half_bound = max(1, max_mult // 2)
        rng = np.random.default_rng(int(cfg.seed) + 10007 * int(cfg.layer_id))
        r = rng.integers(0, half_bound, size=(N,), dtype=np.int64)
        multipliers = (r * 2 + 1).astype(np.int64)
        self.register_buffer("multipliers", torch.from_numpy(multipliers), persistent=False)

    # -- 哈希索引（局部索引，未加表偏移；偏移由 MultiHeadEmbedding 负责） --
    def hash_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B,T) int64（已压缩）→ (B,T,(N-1)*K) 各头局部索引。"""
        assert ids.dim() == 2
        B, T = ids.shape
        dev = ids.device
        ids = ids.to(torch.long)
        N, K = self.N, self.K
        # shifts[k][:, t] = ids[:, t-k]，越界补 pad_id
        shifts = [ids]
        for k in range(1, N):
            pad = torch.full((B, k), self.pad_id, dtype=torch.long, device=dev)
            shifts.append(torch.cat([pad, ids], dim=1)[:, :T])
        mult = self.multipliers
        outs = []
        for n in range(2, N + 1):
            mix = shifts[0] * mult[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, shifts[k] * mult[k])
            for j in range(K):
                outs.append(torch.remainder(mix, self.table_sizes[(n - 2) * K + j]))
        return torch.stack(outs, dim=-1)                     # (B,T,H_tot)

    def hash_step(self, ids_t: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        """单步哈希。ids_t (B,) 当前 token（已压缩）；tail (B,N-1) 历史
        （tail[:, -1] 为 x_{t-1}，初始全 pad）→ (B,(N-1)*K) 局部索引。"""
        assert ids_t.dim() == 1 and tail.dim() == 2 and tail.shape[1] == self.N - 1
        dev = ids_t.device
        ids_t = ids_t.to(torch.long)
        tail = tail.to(torch.long)
        mult = self.multipliers
        outs = []
        for n in range(2, self.N + 1):
            mix = ids_t * mult[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, tail[:, -k] * mult[k])
            for j in range(self.K):
                outs.append(torch.remainder(mix, self.table_sizes[(n - 2) * self.K + j]))
        return torch.stack(outs, dim=-1)                     # (B,H_tot)

    def advance_tail(self, ids_t: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        """把当前 token 推入历史尾巴（维护最近 N-1 个 token）。"""
        if self.N - 1 == 0:
            return tail
        return torch.cat([tail[:, 1:], ids_t.to(torch.long).unsqueeze(1)], dim=1)

    @torch.no_grad()
    def prefetch(self, ids: torch.Tensor) -> torch.Tensor:
        """确定性预取：只吃 token id 就能算出全部表索引（可离线/异步做）。"""
        return self.hash_ids(ids)


class MultiHeadEmbedding(nn.Module):
    """把 (N-1)*K 张 (素数行 × embed_dim/K) 表拼成一张大 Embedding。

    索引为各头局部索引，查表时自动加上各头偏移（与官方实现一致）。
    """

    def __init__(self, table_sizes, embed_dim_per_head: int):
        super().__init__()
        sizes = [int(x) for x in table_sizes]
        offsets = [0]
        for s in sizes[:-1]:
            offsets.append(offsets[-1] + s)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long),
                             persistent=False)
        self.table_sizes = sizes
        self.num_tables = len(sizes)
        self.embed_dim_per_head = int(embed_dim_per_head)
        self.total_rows = int(sum(sizes))
        self.embedding = nn.Embedding(self.total_rows, self.embed_dim_per_head)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx (..., num_tables) 局部索引 → (..., num_tables, embed_dim_per_head)。"""
        assert idx.shape[-1] == self.num_tables
        return self.embedding(idx.to(torch.long) + self.offsets)


# ----------------------------------------------------------------------------
# 短卷积
# ----------------------------------------------------------------------------
class ShortConv(nn.Module):
    """深度可分离因果短卷积 + 逐分支 RMSNorm + SiLU（论文 §2.3，官方 ShortConv）。

    输入/输出 (B,T,M,D)；卷积跨 M·D 个通道做 depthwise，膨胀率 δ=dilation，
    左侧补零保证因果。卷积权重零初始化 → 初始输出恒为 0（恒等映射）。
    """

    def __init__(self, hidden_size: int, kernel_size: int = 4, dilation: int = 3,
                 branches: int = 1, eps: float = 1e-5):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.branches = int(branches)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        assert self.kernel_size >= 1 and self.dilation >= 1
        total = self.hidden_size * self.branches
        self.conv = nn.Conv1d(total, total, self.kernel_size, groups=total, bias=False,
                              padding=(self.kernel_size - 1) * self.dilation,
                              dilation=self.dilation)
        self.norms = nn.ModuleList([nn.RMSNorm(self.hidden_size, eps=eps)
                                    for _ in range(self.branches)])
        self.act = nn.SiLU()
        nn.init.zeros_(self.conv.weight)
        self.keep = (self.kernel_size - 1) * self.dilation

    def _norm_cat(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,T,M,D) → (B,T,M*D)：逐分支 RMSNorm 后按分支拼接。"""
        chunks = [self.norms[i](x[:, :, i, :]) for i in range(self.branches)]
        return torch.cat(chunks, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, M, D = x.shape
        y = self.conv(self._norm_cat(x).transpose(1, 2))[..., :T]   # (B,M*D,T)
        y = self.act(y).transpose(1, 2).reshape(B, T, M, D)
        return y

    def step(self, x_t: torch.Tensor, hist: torch.Tensor | None):
        """单步。x_t (B,1,M,D)；hist (B,keep,M*D) 或 None → (y (B,1,M,D), new_hist)。"""
        B, T, M, D = x_t.shape
        assert T == 1
        cur = self._norm_cat(x_t)                                   # (B,1,M*D)
        if hist is None:
            hist = cur.new_zeros(B, self.keep, M * D)
        seq = torch.cat([hist, cur], dim=1)                         # (B,keep+1,M*D)
        k, d = self.kernel_size, self.dilation
        # w[j] 对应输入位移 j*d（最旧 → 最新）：seq 中下标 j*d（seq 覆盖 t-keep … t）
        keep = self.keep
        pos = torch.arange(k, device=x_t.device) * d
        sel = seq[:, pos, :]                                        # (B,k,M*D)
        w = self.conv.weight[:, 0, :]                               # (M*D,k)
        y = torch.einsum('ck,bkc->bc', w, sel).unsqueeze(1)         # (B,1,M*D)
        y = self.act(y).reshape(B, 1, M, D)
        new_hist = seq[:, 1:, :] if keep > 0 else hist
        return y, new_hist


# ----------------------------------------------------------------------------
# Engram 主体（门控 + 多分支）
# ----------------------------------------------------------------------------
class EngramBranch(nn.Module):
    """DeepSeek Engram 模块：N-gram 查表 → 上下文感知门控 → 短卷积 → 残差。"""

    def __init__(self, cfg: EngramConfig, vocab: CompressedVocab | None = None):
        super().__init__()
        self.cfg = cfg
        self.hidden_size = int(cfg.hidden_size)
        self.branches = int(cfg.branches)
        self.N = int(cfg.max_ngram_size)
        self.K = int(cfg.n_heads_per_ngram)
        assert self.hidden_size >= 1 and self.branches >= 1
        assert int(cfg.embed_dim_per_ngram) % self.K == 0, "embed_dim_per_ngram 须被头数整除"
        self.embed_dim_per_ngram = int(cfg.embed_dim_per_ngram)
        self.embed_dim_per_head = self.embed_dim_per_ngram // self.K
        self.engram_hidden = (self.N - 1) * self.embed_dim_per_ngram
        self.gate_norm = str(cfg.gate_norm)

        # 词表压缩（可无）
        self.vocab = vocab
        if vocab is not None:
            lut = torch.tensor(vocab.lookup, dtype=torch.long)
            self.register_buffer("vocab_lookup", lut, persistent=False)
            eff_vocab = int(vocab.num_new_token)
            eff_pad = int(vocab.lookup_tensor()[int(cfg.pad_id)].item())
        else:
            self.register_buffer("vocab_lookup", None, persistent=False)
            eff_vocab = int(cfg.vocab_size)
            eff_pad = int(cfg.pad_id)
        self.effective_vocab = eff_vocab

        self.hasher = NgramHasher(cfg, eff_vocab, eff_pad)
        self.embedding = MultiHeadEmbedding(self.hasher.table_sizes, self.embed_dim_per_head)
        self.value_proj = nn.Linear(self.engram_hidden, self.hidden_size)
        self.key_projs = nn.ModuleList([
            nn.Linear(self.engram_hidden, self.hidden_size) for _ in range(self.branches)])
        self.norm1 = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.branches)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.branches)])
        dilation = int(cfg.dilation) or self.N
        self.short_conv = (ShortConv(self.hidden_size, kernel_size=cfg.kernel_size,
                                     dilation=dilation, branches=self.branches)
                           if cfg.use_short_conv else None)
        self.pad_id = eff_pad

    # ---------- 词表压缩 / 查表 ----------
    def compress_ids(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(torch.long)
        if self.vocab_lookup is None:
            return ids
        lut = self.vocab_lookup.to(ids.device)
        out = ids.clone()
        mask = ids >= 0
        if mask.any():
            out[mask] = lut[ids[mask]]
        return out

    def lookup_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B,T) 原始/压缩 token → 记忆向量 e_t (B,T,(N-1)*embed_dim_per_ngram)。"""
        local = self.hasher.hash_ids(ids)                        # (B,T,H_tot)
        return self.embedding(local).flatten(start_dim=-2)       # (B,T,(N-1)*E)

    # ---------- 门控 ----------
    def _gate(self, hidden_b: torch.Tensor, emb: torch.Tensor, b: int) -> torch.Tensor:
        """分支 b 的门控标量 alpha_t ∈ (0,1)，shape (B,T)。"""
        keys = self.norm1[b](self.key_projs[b](emb))
        queries = self.norm2[b](hidden_b)
        s = (keys * queries).sum(dim=-1) / math.sqrt(self.hidden_size)
        if self.gate_norm == "signed_sqrt":                      # 官方 demo 的稳定化
            s = s.abs().clamp_min(1e-6).sqrt() * s.sign()
        return torch.sigmoid(s)

    # ---------- 整段 forward ----------
    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor, *,
                compressed: bool = False, return_mem: bool = False,
                return_gate: bool = False):
        """hidden (B,T,D) 或 (B,T,M,D)；input_ids (B,T) 原始 id（compressed=True 则已压缩）。

        返回 out (B,T,M,D)。return_mem 时附带 mem (B,T,D)（门控后 value 的分支均值，
        可作 AttnEngram 的静态记忆向量）；return_gate 时附带 gates (B,T,M)。
        """
        if hidden.dim() == 3:                     # 单流 (B,T,D) → 广播到 M 条分支
            hidden = hidden.unsqueeze(2).expand(-1, -1, self.branches, -1)
        assert hidden.shape[-2] == self.branches and hidden.shape[-1] == self.hidden_size
        ids = input_ids if compressed else self.compress_ids(input_ids)
        emb = self.lookup_embeddings(ids)                        # (B,T,(N-1)*E)
        val = self.value_proj(emb)                               # (B,T,D) 共享 W_V
        gates = torch.stack([self._gate(hidden[:, :, b, :], emb, b)
                             for b in range(self.branches)], dim=-1)   # (B,T,M)
        value = gates.unsqueeze(-1) * val.unsqueeze(2)           # (B,T,M,D)
        out = value if self.short_conv is None else value + self.short_conv(value)
        if return_mem or return_gate:
            res = (out,)
            if return_mem:
                res = res + (value.mean(dim=2),)
            if return_gate:
                res = res + (gates,)
            return res
        return out

    # ---------- 流式 ----------
    def init_state(self, batch: int, device=None) -> SimpleNamespace:
        tail = torch.full((batch, self.N - 1), self.pad_id, dtype=torch.long,
                          device=device)
        return SimpleNamespace(tail=tail, conv_hist=None, seen=0)

    def step(self, hidden_t: torch.Tensor, token_id: torch.Tensor,
             state: SimpleNamespace | None = None, *, compressed: bool = False):
        """单 token 步进。hidden_t (B,D) 或 (B,1,D)；token_id (B,)。

        返回 (out (B,1,M,D), state, mem (B,1,D))。
        """
        if hidden_t.dim() == 2:
            hidden_t = hidden_t.unsqueeze(1)
        if hidden_t.dim() == 3:                   # (B,1,D) → 广播到 M 条分支
            hidden_t = hidden_t.unsqueeze(2).expand(-1, -1, self.branches, -1)
        B = hidden_t.shape[0]
        if state is None:
            state = self.init_state(B, hidden_t.device)
        ids_t = token_id.to(torch.long)
        if not compressed:
            ids_t = self.compress_ids(ids_t)
        local = self.hasher.hash_step(ids_t, state.tail)         # (B,H_tot)
        emb = self.embedding(local).flatten(start_dim=-2)        # (B,(N-1)*E)
        val = self.value_proj(emb)                               # (B,D)
        gates = torch.stack([self._gate(hidden_t[:, 0, b, :], emb, b)
                             for b in range(self.branches)], dim=-1)   # (B,M)
        value = gates.unsqueeze(1).unsqueeze(-1) * val.unsqueeze(1).unsqueeze(2)  # (B,1,M,D)
        if self.short_conv is None:
            out = value
        else:
            conv_y, state.conv_hist = self.short_conv.step(value, state.conv_hist)
            out = value + conv_y
        state.tail = self.hasher.advance_tail(ids_t, state.tail)
        state.seen = int(state.seen) + 1
        return out, state, value.mean(dim=2)

    @torch.no_grad()
    def build_state(self, hidden: torch.Tensor, input_ids: torch.Tensor,
                    compressed: bool = False) -> SimpleNamespace:
        """从整段序列构造流式状态（逐 token 走 step，无梯度；用于 forward→step 衔接）。"""
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(1)
        T = hidden.shape[1]
        state = self.init_state(hidden.shape[0], hidden.device)
        for t in range(T):
            h_t = hidden[:, t] if hidden.shape[1] == T else hidden[:, :1]
            _, state, _ = self.step(h_t, input_ids[:, t], state, compressed=compressed)
        return state

    # ---------- 优化器分组（论文：嵌入 lr×5、无 weight decay） ----------
    def param_groups(self, lr: float, embedding_lr_mult: float = 5.0):
        emb_ids = {id(p) for p in self.embedding.parameters()}
        emb_params = [p for p in self.parameters() if id(p) in emb_ids]
        other = [p for p in self.parameters() if id(p) not in emb_ids]
        return [dict(params=emb_params, lr=lr * embedding_lr_mult, weight_decay=0.0),
                dict(params=other, lr=lr)]

    # ---------- 参数量 ----------
    def param_count(self) -> dict:
        table = self.embedding.embedding.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        return dict(table_params=int(table), total_params=int(total),
                    dense_params=int(total - table))


def engram_table_params(vocab_size: int, n_heads_per_ngram: int = 8,
                        max_ngram_size: int = 3, embed_dim_per_ngram: int = 512,
                        table_rows_per_head: int | None = None) -> int:
    """估算 Engram 嵌入表参数量（不建模块，便于做 Sparsity Allocation 估算）。"""
    K, N = int(n_heads_per_ngram), int(max_ngram_size)
    rows = int(table_rows_per_head or 0) or max(16, 5 * int(vocab_size))
    seen: set = set()
    total_rows = 0
    for _ in range((N - 1) * K):
        p = _next_unseen_prime(rows - 1, seen)   # 与 NgramHasher 完全一致的素数分配
        seen.add(p)
        total_rows += p
    return int(total_rows * (int(embed_dim_per_ngram) // K))
