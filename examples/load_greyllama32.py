# -*- coding: utf-8 -*-
"""Load GreyLlama-3.2-1B = Llama-3.2-1B + RKMv2 (layers 13,14) + PAA/AttnEngram (layer 15).

Usage (from the repo root):
    python examples/load_greyllama32.py

Env:
    GREYLLAMA_BASE  optional local path to Llama-3.2-1B
                    (default: HF id "meta-llama/Llama-3.2-1B"; ModelScope: LLM-Research/Llama-3.2-1B)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from greyparrot import load_greyllama_partial  # noqa: E402

SPEC = {13: "rkm", 14: "rkm", 15: "paa"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights", "GreyLlama-3.2-1B_mixers.pt")


def main():
    model = load_greyllama_partial(SPEC)          # base + replaced mixers (random init)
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
