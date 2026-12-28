import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse, json, math, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import sys
from greyparrot.paa import PAATableConfig, PAALookupFusion
from greyparrot.paa_w import PAAW
from greyparrot.paa_linear import PAALinearFusion
from greyparrot.rkm3 import RKMv3, RKM3Config

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        dt = x.dtype
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(dt) * self.w

class Block(nn.Module):
    def __init__(self, variant, d, W, C):
        super().__init__()
        pc = PAATableConfig(d_model=d, n_heads=4, window=W, basis_slots=32, top_k=2,
                            groups=2, fallback_threshold=1e9, recon_weight=0.05,
                            internal_norm=True, use_rel_pos=True)
        rc = RKM3Config(d_model=d, n_heads=4, modes=4, rank=16, value_rank=8,
                        chunk=32, delta=True, delta_path=True, delta_solver='exact',
                        decay_lo=0.5, decay_hi=0.99, use_qk_temp=True)
        self.norm_p = RMSNorm(d); self.norm_r = RMSNorm(d)
        if variant == 'paa_full_rkm': self.paa = PAALookupFusion(pc)
        elif variant == 'paa_w_rkm': self.paa = PAAW(pc, code_window=C, chunk=64)
        elif variant == 'paa_local_rkm': self.paa = PAAW(pc, code_window=0, chunk=64)
        elif variant == 'paa_l_rkm': self.paa = PAALinearFusion(pc, chunk=64)
        else: raise ValueError(variant)
        self.rkm = RKMv3(rc)
    def forward(self, h):
        y = self.paa(self.norm_p(h)) + self.rkm(self.norm_r(h))
        aux = self.paa.last_aux_loss
        if self.rkm.last_aux_loss is not None: aux = aux + self.rkm.last_aux_loss
        return h + y, aux

class SmallLM(nn.Module):
    def __init__(self, variant, vocab=102400, d=128, n_layer=4, W=32, C=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([Block(variant, d, W, C) for _ in range(n_layer)])
        self.norm = RMSNorm(d); self.vocab = vocab
    def forward(self, ids):
        h = self.emb(ids); aux = 0
        for b in self.blocks:
            h, a = b(h); aux = aux + a
        logits = F.linear(self.norm(h), self.emb.weight)
        self.last_aux_loss = aux / len(self.blocks)
        return logits

VARIANTS = ['paa_full_rkm', 'paa_w_rkm', 'paa_local_rkm', 'paa_l_rkm']

def batches(val, L, n, seed=999):
    g = np.random.default_rng(seed)
    pos = g.integers(0, len(val)-L-1, size=n)
    x = np.stack([np.asarray(val[i:i+L], dtype=np.int64) for i in pos])
    y = np.stack([np.asarray(val[i+1:i+L+1], dtype=np.int64) for i in pos])
    return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()

@torch.no_grad()
def evaluate(model, vx, vy, W, C, bs=8, position=False):
    model.eval(); total = 0.0; tok = 0
    buckets = torch.zeros(3, device='cuda'); counts = torch.zeros(3, device='cuda')
    for i in range(0, len(vx), bs):
        x, y = vx[i:i+bs], vy[i:i+bs]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, model.vocab), y.reshape(-1), reduction='none').view(y.shape)
        total += float(ce.sum()); tok += y.numel()
        if position:
            p = torch.arange(y.shape[1], device='cuda')
            bi = torch.where(p < W, 0, torch.where(p < W+C, 1, 2))
            buckets += torch.stack([ce[:, bi == j].sum() for j in range(3)])
            counts += torch.tensor([(bi == j).sum().item()*y.shape[0] for j in range(3)], device='cuda')
    model.train()
    ans = total / tok
    if position:
        return ans, [(buckets[j]/counts[j].clamp_min(1)).item() for j in range(3)]
    return ans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=2026); ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--batch', type=int, default=4); ap.add_argument('--seq', type=int, default=256)
    ap.add_argument('--window', type=int, default=32); ap.add_argument('--code-window', type=int, default=64)
    ap.add_argument('--variants', default=','.join(VARIANTS)); ap.add_argument('--val-n', type=int, default=128)
    ap.add_argument('--long-eval', action='store_true')
    ap.add_argument('--out', default='/root/autodl-tmp/paa_rkm_full_enhance')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    train = np.load('/root/autodl-tmp/gp1b/train_0.npy', mmap_mode='r')
    val = np.load('/root/autodl-tmp/gp1b/val_0.npy', mmap_mode='r')
    vx, vy = batches(val, a.seq, a.val_n)
    # 所有变体共享同一份完整初始权重；PAA-L 仅额外保留 lin_scale。
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    common = SmallLM('paa_full_rkm', W=a.window, C=a.code_window).state_dict()
    summary = []
    for name in a.variants.split(','):
        torch.manual_seed(a.seed + 991); torch.cuda.manual_seed_all(a.seed + 991)
        model = SmallLM(name, W=a.window, C=a.code_window).cuda()
        model.load_state_dict(common, strict=False)
        nparam = sum(p.numel() for p in model.parameters())
        lr = 5e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
        rg = np.random.default_rng(20261228 + (a.seed-2026))
        starts = rg.integers(0, len(train)-a.seq-1, size=a.steps*a.batch)
        torch.cuda.reset_peak_memory_stats()
        ve0, pos0 = evaluate(model, vx, vy, a.window, a.code_window, position=True)
        best = ve0; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        trace = []; t0 = time.time(); nan_skip = 0
        for step in range(1, a.steps+1):
            ids = starts[(step-1)*a.batch:step*a.batch]
            xb = np.stack([np.asarray(train[i:i+a.seq], dtype=np.int64) for i in ids])
            yb = np.stack([np.asarray(train[i+1:i+a.seq+1], dtype=np.int64) for i in ids])
            xb = torch.from_numpy(xb).cuda(); yb = torch.from_numpy(yb).cuda()
            warm = max(10, a.steps//20)
            lm = step/warm if step < warm else 0.1 + 0.9*0.5*(1+math.cos(math.pi*(step-warm)/max(1,a.steps-warm)))
            for pg in opt.param_groups: pg['lr'] = lr*lm
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(xb)
                ce = F.cross_entropy(logits.float().reshape(-1, model.vocab), yb.reshape(-1))
                loss = ce + 0.01*model.last_aux_loss
            if not torch.isfinite(loss):
                nan_skip += 1; opt.zero_grad(set_to_none=True); continue
            loss.backward(); gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % max(1, a.steps//6) == 0 or step == 1:
                trace.append(dict(step=step, ce=round(float(ce),4), gn=round(float(gn),3), sec=round(time.time()-t0,1)))
                print(name, trace[-1], flush=True)
            if step % max(1, a.steps//2) == 0 or step == a.steps:
                ve = evaluate(model, vx, vy, a.window, a.code_window)
                if ve < best:
                    best = ve; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                print(name, 'step', step, 'val', round(ve,5), 'best', round(best,5), flush=True)
        train_sec = time.time()-t0
        ve, pos = evaluate(model, vx, vy, a.window, a.code_window, position=True)
        if ve < best:
            best = ve; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        item = dict(seed=a.seed, variant=name, params=nparam, steps=a.steps, batch=a.batch,
                    seq=a.seq, window=a.window, code_window=a.code_window,
                    tokens_seen=a.steps*a.batch*a.seq, val_ce_start=round(ve0,5),
                    val_ce_final=round(ve,5), val_ce_best=round(best,5),
                    position_ce_start=[round(x,5) for x in pos0], position_ce_final=[round(x,5) for x in pos],
                    position_buckets=['0:W','W:W+C','W+C:T'], nan_or_nonfinite=nan_skip,
                    train_seconds=round(train_sec,2), train_tokens_per_sec=round(a.steps*a.batch*a.seq/train_sec,1),
                    peak_memory_mib=round(torch.cuda.max_memory_allocated()/2**20,1), trace=trace)
        if a.long_eval:
            item['context_ce'] = {}
            for L, n, bs in [(512,64,4),(1024,32,2)]:
                lx, ly = batches(val, L, n, seed=1000+L)
                item['context_ce'][str(L)] = round(evaluate(model,lx,ly,a.window,a.code_window,bs=bs),5)
                del lx,ly
        summary.append(item)
        with open(os.path.join(a.out,f'summary_seed{a.seed}.json'),'w') as f: json.dump(summary,f,indent=2)
        torch.save(dict(model=model.state_dict(), item=item, config=vars(a)), os.path.join(a.out,f'{name}_seed{a.seed}_final.pt'))
        torch.save(dict(model=best_state, item=item, config=vars(a)), os.path.join(a.out,f'{name}_seed{a.seed}_best.pt'))
        print('RESULT',json.dumps(item,ensure_ascii=False),flush=True)
        del model,opt,best_state; torch.cuda.empty_cache()
    print('SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__': main()
