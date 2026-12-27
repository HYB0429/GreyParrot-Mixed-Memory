# -*- coding: utf-8 -*-
"""GreyParrot-1B + Block AttnRes（5×(3×RKMv3+PAA)）训练：fp16 autocast（MLP/head）+ mixer fp32，V100。"""
import argparse, glob, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import gp1b_ar

OUT = "/root/autodl-tmp/gp1b_ar"


def get_batch(data, B, T, gen):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix]).long()
    y = torch.stack([data[i + 1:i + T + 1] for i in ix]).long()
    return x.cuda(), y.cuda()


def ce_chunked(h, y, head, chunk=2048):
    B, T, D = h.shape
    hf = h.reshape(-1, D); yf = y.reshape(-1)
    tot = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(yf), chunk):
        tot = tot + F.cross_entropy(head(hf[i:i + chunk]).float(), yf[i:i + chunk], reduction="sum")
    return tot / len(yf)


@torch.no_grad()
def evaluate(model, val, batches=6, B=4, T=512, seed=7, dtype=torch.float16):
    model.eval(); gen = torch.Generator().manual_seed(seed); tot = 0.0
    for _ in range(batches):
        x, y = get_batch(val, B, T, gen)
        with torch.autocast("cuda", dtype=dtype):
            h, _ = model.forward_hidden(x)
        tot += float(ce_chunked(h, y, model.head, 2048))
    model.train(); return tot / batches


@torch.no_grad()
def generate(model, tok, prompts, n_new=48, dtype=torch.float16):
    model.eval(); outs = []
    for p in prompts:
        ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], device="cuda")
        x = ids; gen_ids = []
        for _ in range(n_new):
            with torch.autocast("cuda", dtype=dtype):
                lo, _ = model(x)
            nt = int(lo[0, -1].float().argmax()); gen_ids.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device="cuda")], 1)
        outs.append(dict(prompt=p, out=tok.decode(gen_ids, skip_special_tokens=True)))
    model.train(); return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--tag", default="gp1b_ar")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--ff", type=int, default=5120)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--paa-slots", type=int, default=128)
    ap.add_argument("--rkm-kind", default="rkm3")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", default="")
    ap.add_argument("--skip-steps", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(42)
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/root/work/tok")

    shards = [s for s in sorted(glob.glob(f"{a.out}/train_*.npy")) if os.path.getsize(s) > 10**6]
    if not shards:
        shards = sorted(glob.glob("/root/autodl-tmp/gp1b/train_*.npy"))
    print("train shards:", [os.path.basename(s) for s in shards], flush=True)
    train = torch.from_numpy(np.concatenate([np.load(s) for s in shards]))
    val = torch.from_numpy(np.load("/root/autodl-tmp/gp1b/val_0.npy"))
    print(f"tokens: train {len(train)/1e6:.1f}M  val {len(val)/1e6:.1f}M", flush=True)

    model = gp1b_ar.build(n_blocks=a.n_blocks, ff=a.ff, chunk=a.chunk, paa_slots=a.paa_slots, rkm_kind=a.rkm_kind,
                          mixer_fp32=True).cuda()
    npar = model.n_params()
    print(f"GreyParrot-1B-AttnRes params: {npar/1e6:.2f}M  5×[3×{a.rkm_kind}+PAA]  d={model.cfg['d']} H={model.cfg['n_heads']} ff={a.ff} chunk={a.chunk}", flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu"); model.load_state_dict(ck["model"])
        print(f"[resume] {a.resume} step={ck.get('step')} val_ce={ck.get('val_ce')}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd, fused=True)

    def lr_at(g):
        if g < a.warmup:
            return a.lr * (g + 1) / a.warmup
        p = (g - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    gen = torch.Generator().manual_seed(1234)
    hist = []
    vce0 = evaluate(model, val, a.eval_batches, dtype=dtype)
    print(f"[eval    0] val_ce={vce0:.4f} (ppl {math.exp(vce0):.1f})", flush=True)
    hist.append(dict(step=a.skip_steps, val_ce=vce0)); best = vce0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); tlog = t0; ntok = 0; run = None; skipped = 0
    log_path = os.path.join(a.out, f"{a.tag}_log.json")
    step = 0
    for k in range(1, a.steps - a.skip_steps + 1):
        step = a.skip_steps + k
        lr = lr_at(step - 1)
        for g in opt.param_groups: g["lr"] = lr
        x, y = get_batch(train, a.batch, a.seq, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            h, aux = model.forward_hidden(x)
            loss = ce_chunked(h, y, model.head, 2048)
        if not torch.isfinite(loss):
            skipped += 1; print(f"[skip] step {k} non-finite loss", flush=True)
            del h, loss; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        loss.backward()
        gfin = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if not gfin:
            skipped += 1; print(f"[skip] step {k} non-finite grad", flush=True)
            del h, loss; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ntok += a.batch * a.seq
        lv = float(loss.detach()); run = lv if run is None else 0.9 * run + 0.1 * lv
        if k % a.log_every == 0 or k == 1:
            dt = time.time() - tlog; el = time.time() - t0
            print(f"[step {step:5d}] loss={lv:.4f} ema={run:.4f} |g|={float(gn):.2f} lr={lr:.2e} "
                  f"{el/60:.1f}min {ntok/max(dt,1e-6):.0f} tok/s ({dt/max(1,(k % a.log_every or a.log_every))*1000:.0f} ms/step) peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB skip={skipped}", flush=True)
            tlog = time.time(); ntok = 0
        if k % 50 == 0:
            hist.append(dict(step=step, loss=round(lv, 4), ema=round(run, 4)))
        if a.eval_every and step % a.eval_every == 0:
            vce = evaluate(model, val, a.eval_batches, dtype=dtype)
            hist.append(dict(step=step, val_ce=vce))
            print(f"[eval  {step:5d}] val_ce={vce:.4f} (ppl {math.exp(vce):.1f})  ({time.time()-t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()
            if vce < best:
                best = vce
                torch.save({"step": step, "model": model.state_dict(), "cfg": model.cfg, "val_ce": vce, "args": vars(a)}, os.path.join(a.out, f"{a.tag}_best.pt"))
            json.dump(dict(tag=a.tag, cfg=model.cfg, params=npar, args=vars(a), history=hist, best_val=best), open(log_path, "w"), indent=1)
        if time.time() - t0 > a.max_minutes * 60:
            print(f"[time] {a.max_minutes} min reached at step {step}", flush=True); break
    vce = evaluate(model, val, a.eval_batches, dtype=dtype)
    print(f"[final] step={step} val_ce={vce:.4f} (ppl {math.exp(vce):.1f}) skips={skipped}", flush=True)
    torch.save({"step": step, "model": model.state_dict(), "cfg": model.cfg, "val_ce": vce, "args": vars(a)}, os.path.join(a.out, f"{a.tag}_final.pt"))
    gens = generate(model, tok, ["人工智能的发展", "def fibonacci(n):\n", "The capital of France is", "机器学习是"], 48, dtype=dtype)
    for g in gens: print("=== GEN", repr(g["prompt"]), "\n", g["out"], flush=True)
    json.dump(dict(tag=a.tag, cfg=model.cfg, params=npar, args=vars(a), history=hist, best_val=best, final_val=vce, gens=gens),
              open(log_path, "w"), indent=1, ensure_ascii=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
