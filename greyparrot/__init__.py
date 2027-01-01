"""GreyParrot: A Mixed-Memory Sparse Architecture.

Components:
  * PAA (Pointer-Addressed Attention)  — pointer-addressed attention / associative memory (AttnEngram)
  * RKMv2 (Recurrent Key Memory v2)    — multi-scale low-rank recurrent key memory (O(1) state)
  * AttnEngram                         — core Attention Engram: lookup-table KV inside the attention path
  * DeepSeek Engram (engram.py)        — hash N-gram static memory: compressed vocab, multi-head hash,
                                         context-aware gate, short causal conv, multi-branch shared value
  * AttnEngram-EA (paa_engram.py)      — Engram-augmented AttnEngram: static N-gram + dynamic KV codebook
  * AttnEngram-LUT (paa_lut.py)        — lookup-table AttnEngram: hash-address O(1) KV table (Engram idea)
  * AttnEngram-Hybrid (paa_hybrid.py)  — LUT + PQ combined: residual codes / KV gate / attention-residual gate
"""

from .paa import PAALookupFusion, PAATableConfig
from .rkm import RKMv2, RKMConfig
from .paa_shared import SharedPAAProducer, SharedPAAReader
from .paa_q import PAALookupFusionQ, q_bytes_per_token_head, q_state_bytes_total
from .paa_pq import AttnEngramPQ, PAAPQConfig, pq_bytes_per_token_head, pq_state_bytes_total
from .engram import (CompressedVocab, NgramHasher, MultiHeadEmbedding, ShortConv,
                     EngramBranch, EngramConfig, engram_table_params)
from .paa_engram import AttnEngramEA, PAAEngramConfig
from .paa_lut import (AttnEngramLUT, PAALUTConfig, lut_table_sizes,
                      lut_table_params, lut_table_bytes, lut_state_bytes_total)
from .paa_hybrid import (AttnEngramHybrid, PAAHybridConfig,
                         hybrid_bytes_per_token_head, hybrid_state_bytes_total)
from .qwen35_replace import load_partial as load_greyqwen35_partial, PartialModel as Qwen35PartialModel
from .llama32_replace import load_partial as load_greyllama_partial, PartialModel as LlamaPartialModel

__all__ = [
    "PAALookupFusion", "PAATableConfig",
    "RKMv2", "RKMConfig",
    "SharedPAAProducer", "SharedPAAReader",
    "PAALookupFusionQ", "q_bytes_per_token_head", "q_state_bytes_total",
    "AttnEngramPQ", "PAAPQConfig", "pq_bytes_per_token_head", "pq_state_bytes_total",
    "CompressedVocab", "NgramHasher", "MultiHeadEmbedding", "ShortConv",
    "EngramBranch", "EngramConfig", "engram_table_params",
    "AttnEngramEA", "PAAEngramConfig",
    "AttnEngramLUT", "PAALUTConfig", "lut_table_sizes", "lut_table_params",
    "lut_table_bytes", "lut_state_bytes_total",
    "AttnEngramHybrid", "PAAHybridConfig", "hybrid_bytes_per_token_head",
    "hybrid_state_bytes_total",
    "load_greyqwen35_partial", "Qwen35PartialModel",
    "load_greyllama_partial", "LlamaPartialModel",
]
