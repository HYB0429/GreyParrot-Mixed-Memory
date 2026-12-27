# -*- coding: utf-8 -*-
"""GreyParrot-1B（18×RKMv3 + 1×PAA 1.1，d=2048 H=16 ff=6144）在 GreyParrot-v4 上训练（V100：fp16 autocast + GradScaler）。"""
import argparse, glob, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import gp1b

OUT = "/root/autodl-tmp/gp1b"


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
        lg = head(hf[i:i + chunk]).float()
        tot = tot + F.cross_entropy(lg, yf[i:i + chunk], reduction="sum")
    return tot / len(yf)


@torch.no_grad()
def evaluate(model, val, batches=8, B=4, T=512, seed=7):
    model.eval(); gen = torch.Generator().manual_seed(seed); tot = 0.0
    for _ in range(batches):
        x, y = get_batch(val, B, T, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            h, _ = model.forward_hidden(x)
        tot += float(ce_chunked(h, y, model.head, 2048))
    model.train(); return tot / batches


@torch.no_grad()
def generate(model, tok, prompts, n_new=48):
    model.eval(); outs = []
    for p in prompts:
        ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], device="cuda")
        x = ids; gen_ids = []
        for _ in range(n_new):
            with torch.autocast("cuda", dtype=torch.float16):
                lo, _ = model(x)
            nt = int(lo[0, -1].float().argmax()); gen_ids.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device="cuda")], 1)
        outs.append(dict(prompt=p, out=tok.decode(gen_ids, skip_special_tokens=True)))
    model.train(); return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--tag", default="gp1b")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-rkm", type=int, default=18)
    ap.add_argument("--paa-slots", type=int, default=128)
    ap.add_argument("--resume", default="")
    ap.add_argument("--skip-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(42)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/root/work/tok")

    shards = [s for s in sorted(glob.glob(f"{a.out}/train_*.npy")) if os.path.getsize(s) > 10**6 and time.time() - os.path.getmtime(s) > 10]
    print("train shards:", [os.path.basename(s) for s in shards], flush=True)
    train = torch.from_numpy(np.concatenate([np.load(s) for s in shards]))
    val = torch.from_numpy(np.load(f"{a.out}/val_0.npy"))
    print(f"tokens: train {len(train)/1e6:.1f}M  val {len(val)/1e6:.1f}M", flush=True)

    model = gp1b.build(n_rkm=a.n_rkm, paa_slots=a.paa_slots).cuda()
    npar = model.n_params()
    print(f"GreyParrot-1B params: {npar/1e6:.2f}M  layers={len(model.cfg['layers'])} d={model.cfg['d']} H={model.cfg['n_heads']} ff={model.cfg['ff']}", flush=True)
    print("  block0", round(sum(p.numel() for p in model.blocks[0].parameters()) / 1e6, 2), "M; paa block", round(sum(p.numel() for p in model.blocks[-1].parameters()) / 1e6, 2), "M", flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu"); model.load_state_dict(ck["model"])
        print(f"[resume] {a.resume} step={ck.get('step')} val_ce={ck.get('val_ce')}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd, fused=True)
    scaler = torch.cuda.amp.GradScaler(init_scale=2.0 ** 15, growth_interval=200)

    def lr_at(g):
        if g < a.warmup:
            return a.lr * (g + 1) / a.warmup
        p = (g - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (a.min_lr_ratio + (1 - a.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    gen = torch.Generator().manual_seed(1234)
    hist = []
    vce0 = evaluate(model, val, a.eval_batches)
    print(f"[eval    0] val_ce={vce0:.4f} (ppl {math.exp(vce0):.1f})", flush=True)
    hist.append(dict(step=0, val_ce=vce0)); best = vce0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); tlog = t0; ntok = 0; run = None
    log_path = os.path.join(a.out, f"{a.tag}_log.json")
    for k in range(1, a.steps - a.skip_steps + 1):
        step = a.skip_steps + k
        lr = lr_at(step - 1)
        for g in opt.param_groups: g["lr"] = lr
        x, y = get_batch(train, a.batch, a.seq, gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            h, aux = model.forward_hidden(x)
            loss = ce_chunked(h, y, model.head, 2048) + 0.0 * aux
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        ntok += a.batch * a.seq
        lv = float(loss.detach()); run = lv if run is None else 0.9 * run + 0.1 * lv
        if k % a.log_every == 0 or k == 1:
            dt = time.time() - tlog; el = time.time() - t0
            print(f"[step {step:5d}] loss={lv:.4f} ema={run:.4f} |g|={float(gn):.2f} scale={scaler.get_scale():.0f} lr={lr:.2e} "
                  f"{el/60:.1f}min {ntok/max(dt,1e-6):.0f} tok/s ({dt/max(1,(k % a.log_every or a.log_every))*1000:.0f} ms/step) peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
            tlog = time.time(); ntok = 0
        if k % 50 == 0:
            hist.append(dict(step=step, loss=round(lv, 4), ema=round(run, 4)))
        if a.eval_every and step % a.eval_every == 0:
            vce = evaluate(model, val, a.eval_batches)
            hist.append(dict(step=step, val_ce=vce))
            print(f"[eval  {step:5d}] val_ce={vce:.4f} (ppl {math.exp(vce):.1f})  ({time.time()-t0:.0f}s)", flush=True)
            if vce < best:
                best = vce
                torch.save({"step": step, "model": model.state_dict(), "cfg": model.cfg, "val_ce": vce}, os.path.join(a.out, f"{a.tag}_best.pt"))
            json.dump(dict(tag=a.tag, cfg=model.cfg, params=npar, args=vars(a), history=hist, best_val=best), open(log_path, "w"), indent=1)
        if time.time() - t0 > a.max_minutes * 60:
            print(f"[time] {a.max_minutes} min reached at step {step}", flush=True); break
    vce = evaluate(model, val, a.eval_batches)
    print(f"[final] step={step} val_ce={vce:.4f} (ppl {math.exp(vce):.1f})", flush=True)
    torch.save({"step": step, "model": model.state_dict(), "cfg": model.cfg, "val_ce": vce}, os.path.join(a.out, f"{a.tag}_final.pt"))
    gens = generate(model, tok, ["人工智能的发展", "def fibonacci(n):\n", "The capital of France is", "机器学习是"], 48)
    for g in gens: print("=== GEN", repr(g["prompt"]), "\n", g["out"], flush=True)
    json.dump(dict(tag=a.tag, cfg=model.cfg, params=npar, args=vars(a), history=hist, best_val=best, final_val=vce, gens=gens),
              open(log_path, "w"), indent=1, ensure_ascii=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
