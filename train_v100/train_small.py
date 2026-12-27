# -*- coding: utf-8 -*-
"""小模型三方同台：csa2 | gp | std —— 同数据(同 batch 序列)、同 lr/warmup、同 token 预算，V100 fp16。"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F


def build_model(arch):
    if arch == "csa2":
        import csa2_v100 as C
        return C.build(d=512, n_heads=8, head_dim=64, rope_head_dim=16, q_lora=192, o_groups=4, o_lora=128, window=64,
                       index_n_heads=8, index_head_dim=32, index_topk=32, ff=1280, n_swa_layers=2, groups=2, group_size=4)
    if arch == "gp":
        import gp1b
        return gp1b.build(d=512, n_heads=8, ff=1280, n_rkm=8, paa_slots=64, chunk=64)
    if arch == "std":
        import std_small
        return std_small.build(d=512, n_heads=8, ff=1280, n_layers=9)
    raise ValueError(arch)


def get_batch(data, B, T, gen):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix]).long()
    y = torch.stack([data[i + 1:i + T + 1] for i in ix]).long()
    return x.cuda(), y.cuda()


def ce_chunked(h, y, head, chunk=2048):
    hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
    tot = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(yf), chunk):
        tot = tot + F.cross_entropy(head(hf[i:i + chunk]).float(), yf[i:i + chunk], reduction="sum")
    return tot / len(yf)


@torch.no_grad()
def evaluate(model, val, batches=6, B=8, T=512, seed=7):
    model.eval(); gen = torch.Generator().manual_seed(seed); tot = 0.0
    for _ in range(batches):
        x, y = get_batch(val, B, T, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            h, _ = model.forward_hidden(x)
        tot += float(ce_chunked(h, y, model.head))
    model.train(); return tot / batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--out", default="/root/autodl-tmp/small")
    a = ap.parse_args()
    tag = a.arch
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(42)
    model = build_model(a.arch).cuda()
    npar = model.n_params()
    print(f"[{tag}] params {npar/1e6:.2f}M", flush=True)
    train = torch.from_numpy(np.load("/root/autodl-tmp/gp1b/train_0.npy"))
    val = torch.from_numpy(np.load("/root/autodl-tmp/gp1b/val_0.npy"))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd, fused=True)

    def lr_at(g):
        if g < a.warmup: return a.lr * (g + 1) / a.warmup
        p = (g - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    gen = torch.Generator().manual_seed(1234); hist = []
    v0 = evaluate(model, val, a.eval_batches)
    print(f"[{tag} eval 0] val_ce={v0:.4f}", flush=True); hist.append(dict(step=0, val_ce=v0))
    t0 = time.time(); tlog = t0; ntok = 0
    log_path = os.path.join(a.out, f"{tag}_log.json")
    step = 0
    for k in range(1, a.steps + 1):
        step = k
        for g in opt.param_groups: g["lr"] = lr_at(k - 1)
        x, y = get_batch(train, a.batch, a.seq, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            h, aux = model.forward_hidden(x)
            loss = ce_chunked(h, y, model.head) + (aux if isinstance(aux, torch.Tensor) else 0.0)
        if not torch.isfinite(loss):
            print(f"[{tag}] skip non-finite step {k}", flush=True); del h, loss; opt.zero_grad(set_to_none=True); continue
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ntok += a.batch * a.seq
        if k % a.log_every == 0 or k == 1:
            dt = time.time() - tlog
            print(f"[{tag} step {k:5d}] loss={float(loss):.4f} |g|={float(gn):.2f} lr={lr_at(k-1):.2e} {(time.time()-t0)/60:.1f}min {ntok/max(dt,1e-6):.0f} tok/s ({dt/max(1,(k % a.log_every or a.log_every))*1000:.0f} ms/step) peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
            tlog = time.time(); ntok = 0
        if a.eval_every and k % a.eval_every == 0:
            v = evaluate(model, val, a.eval_batches); hist.append(dict(step=k, val_ce=v))
            print(f"[{tag} eval {k:5d}] val_ce={v:.4f} (ppl {math.exp(v):.1f})", flush=True)
            json.dump(dict(arch=a.arch, params=npar, args=vars(a), history=hist), open(log_path, "w"), indent=1)
            torch.cuda.empty_cache()
        if time.time() - t0 > a.max_minutes * 60:
            print(f"[{tag}] time budget reached at step {k}", flush=True); break
    v = evaluate(model, val, a.eval_batches); hist.append(dict(step=step, val_ce=v))
    print(f"[{tag} final] step={step} val_ce={v:.4f}", flush=True)
    torch.save({"arch": a.arch, "model": model.state_dict(), "step": step, "val_ce": v}, os.path.join(a.out, f"{tag}_final.pt"))
    json.dump(dict(arch=a.arch, params=npar, args=vars(a), history=hist), open(log_path, "w"), indent=1)


if __name__ == "__main__":
    main()
