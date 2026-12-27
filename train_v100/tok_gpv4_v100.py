# -*- coding: utf-8 -*-
"""GreyParrot-v4 parquet → 每 shard 一个 uint32 npy（V100 机）"""
import sys, os, glob, time
import numpy as np, pandas as pd
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/work/tok")
SRC = "/root/autodl-tmp/gpv4"; OUT = "/root/autodl-tmp/gp1b"
os.makedirs(OUT, exist_ok=True)
def proc(tag, files):
    for f in files:
        out = f"{OUT}/{tag}_{os.path.basename(f).replace('.parquet','')}.npy".replace("part-0000", "")
        out = f"{OUT}/{tag}_{os.path.basename(f).split('.')[0].replace('part-0000','')}.npy"
        if os.path.exists(out): continue
        t0 = time.time(); ids = []
        df = pd.read_parquet(f, columns=["text"]); texts = df["text"].tolist()
        for i in range(0, len(texts), 2000):
            enc = tok(texts[i:i+2000], add_special_tokens=False)["input_ids"]
            for e in enc: ids.extend(e)
        arr = np.asarray(ids, dtype=np.uint32); np.save(out, arr)
        print(tag, os.path.basename(f), len(texts), "->", len(arr), "tok", round(time.time()-t0), "s", flush=True)
proc("val", sorted(glob.glob(f"{SRC}/val/part-*.parquet")))
proc("train", sorted(glob.glob(f"{SRC}/train/part-*.parquet")))
print("TOKENIZE_DONE", flush=True)
