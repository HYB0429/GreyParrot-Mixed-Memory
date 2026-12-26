"""Print per-token / per-table bytes of PAA code formats (v1 vs PAA-Q variants).

Run from the repo root:  python examples/paa_q_bytes.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from greyparrot.paa_q import q_state_bytes_total

CONFIGS = [
    ("v1  27 B/head (int16 idx + fp32 w x K + flag + eidx)", dict(top_k=2, q_w="fp32", q_single=False)),
    ("v2q16 8 B/head (int8 idx + single fp16 w)", dict(top_k=2, q_w="fp16", q_single=True)),
    ("v3q8  6 B/head (int8 idx + single fp8 w)", dict(top_k=2, q_w="fp8", q_single=True)),
    ("v4top1 2 B/head (K=1, no weight)", dict(top_k=1, q_w="fp32", q_single=False)),
]

for H, label in [(4, "toy 1.2M / 4 heads"), (8, "Qwen3.5-0.8B / 8 heads")]:
    print(f"\n== {label} (d_model={H*32}, window=16, 6 PAA layers, B=1) ==")
    for name, cfg in CONFIGS:
        r4 = q_state_bytes_total(4096, H=H, **cfg)
        r16 = q_state_bytes_total(16384, H=H, **cfg)
        print(f"{name:58s} {r4['per_token']:4d} B/token | T=4096 {r4['total']/2**20:6.3f} MiB | T=16384 {r16['total']/2**20:7.3f} MiB")
