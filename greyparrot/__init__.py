"""GreyParrot: A Mixed-Memory Sparse Architecture.

Components:
  * PAA (Pointer-Addressed Attention)  — pointer-addressed attention / associative memory (AttnEngram)
  * RKMv2 (Recurrent Key Memory v2)    — multi-scale low-rank recurrent key memory (O(1) state)
  * AttnEngram                         — core Attention Engram: lookup-table KV inside the attention path
"""

from .paa import PAALookupFusion, PAATableConfig
from .rkm import RKMv2, RKMConfig
from .paa_shared import SharedPAAProducer, SharedPAAReader
from .paa_q import PAALookupFusionQ, q_bytes_per_token_head, q_state_bytes_total
from .paa_pq import AttnEngramPQ, PAAPQConfig, pq_bytes_per_token_head, pq_state_bytes_total
from .qwen35_replace import load_partial as load_greyqwen35_partial, PartialModel as Qwen35PartialModel
from .llama32_replace import load_partial as load_greyllama_partial, PartialModel as LlamaPartialModel

__all__ = [
    "PAALookupFusion", "PAATableConfig",
    "RKMv2", "RKMConfig",
    "SharedPAAProducer", "SharedPAAReader",
    "PAALookupFusionQ", "q_bytes_per_token_head", "q_state_bytes_total",
    "AttnEngramPQ", "PAAPQConfig", "pq_bytes_per_token_head", "pq_state_bytes_total",
    "load_greyqwen35_partial", "Qwen35PartialModel",
    "load_greyllama_partial", "LlamaPartialModel",
]
