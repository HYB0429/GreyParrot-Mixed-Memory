# -*- coding: utf-8 -*-
"""Load GreyQwen-3.5-0.8B = Qwen3.5-0.8B-Base + RKMv2 (layers 21,22) + PAA/AttnEngram (layer 23).

Usage (from the repo root):
    python examples/load_greyqwen35.py

Env:
    GREYQWEN_BASE   optional local path to Qwen3.5-0.8B-Base
                    (default: HF id "Qwen/Qwen3.5-0.8B-Base"; ModelScope: Qwen/Qwen3.5-0.8B-Base)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from greyparrot import load_greyqwen35_partial  # noqa: E402

SPEC = {21: "rkm", 22: "rkm", 23: "paa"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights", "GreyQwen-3.5-0.8B_mixers.pt")


def main():
    model = load_greyqwen35_partial(SPEC)          # base + replaced mixers (random init)
    ck = torch.load(WEIGHTS, map_location="cpu")
    print("ckpt spec:", ck.get("spec"), "step:", ck.get("step"))
    model.load_mixers_state_dict(ck["mixers"])    # load trained mixer weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    ids = torch.tensor([[1, 2, 3, 4]], device=device)
    with torch.no_grad():
        h, aux = model(ids)
    print("hidden:", tuple(h.shape), "aux:", [float(a) for a in aux])


if __name__ == "__main__":
    main()
