import os, sys, json, time, gzip, argparse, statistics
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', type=str, default='/root/autodl-tmp/qwen35_08b_paa_lora_joint_v3.pt')
ap.add_argument('--n_cap', type=int, default=4)
ap.add_argument('--n_tr', type=int, default=3)
ap.add_argument('--seq', type=int, default=512)
args = ap.parse_args()

DIR = '/root/autodl-tmp/qwen35_08b'
ST = DIR + '/model.safetensors-00001-of-00001.safetensors'
FULL_CFG = json.load(open(DIR + '/config.json'))
TEXT_CFG = Qwen3_5TextConfig(**FULL_CFG['text_config'])
TEXT_CFG._attn_implementation = 'sdpa'
FULL_LAYERS = [i for i, lt in enumerate(TEXT_CFG.layer_types) if lt == 'full_attention']
tok = AutoTokenizer.from_pretrained(DIR)
torch.set_default_dtype(torch.bfloat16)
model = Qwen3_5TextModel(TEXT_CFG)
torch.set_default_dtype(torch.float32)
model.eval()
with safe_open(ST, framework='pt') as f:
    prefix = 'model.language_model.'
    params, bufs = dict(model.named_parameters()), dict(model.named_buffers())
    for kn in f.keys():
        if kn.startswith(prefix):
            dst = params.get(kn[len(prefix):], bufs.get(kn[len(prefix):]))
            if dst is not None:
                t = f.get_tensor(kn)
                with torch.no_grad(): dst.copy_(t.to(dst.dtype))
                del t
model = model.cuda()
for n, p in model.named_parameters(): p.requires_grad_(False)

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
BK = ck['basis_K_post_perlayer'].float().cuda(); BV = ck['basis_V_perlayer'].float().cuda()
TOP_K, TAU = 4, 0.1

CAP = {'on': False, 'kv': {}}
_base_sdpa = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']
def attn_cap(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if CAP['on'] and module.layer_idx in FULL_LAYERS:
        CAP['kv'].setdefault(module.layer_idx, []).append((key.detach().float().clone(), value.detach().float().clone()))
    return _base_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_cap

def build_seqs(seq_len, max_texts=10000):
    texts = []
    with gzip.open('/root/autodl-tmp/GreyParrot-v4-Train/data/val/val.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i >= max_texts: break
            obj = json.loads(line)
            t = obj.get('text') or obj.get('content') or ''
            if len(t) > 300: texts.append(t)
    buf, seqs = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=False)['input_ids']
        buf.extend(ids)
        while len(buf) >= seq_len + 1:
            seqs.append(buf[:seq_len + 1]); buf = buf[seq_len + 1:]
    return torch.tensor(seqs, dtype=torch.long, device='cuda')

all_seqs = build_seqs(args.seq)
eval_seqs = all_seqs[-args.n_cap:]
K_all, V_all = {}, {}
with torch.no_grad():
    for i in range(args.n_cap):
        CAP['on'] = True; CAP['kv'] = {}
        _ = model(input_ids=eval_seqs[i][:-1].unsqueeze(0), use_cache=False)
        CAP['on'] = False
        for li in FULL_LAYERS:
            kq, vq = CAP['kv'][li][0]
            K_all.setdefault(li, []).append(kq[0]); V_all.setdefault(li, []).append(vq[0])
        del CAP['kv']
print('[capture] done', flush=True)

def rel(X, rec): return ((X - rec).pow(2).sum(-1).sqrt() / X.pow(2).sum(-1).sqrt().clamp_min(1e-8)).mean().item()

def km(X, S, iters=30, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=X.device)[:S]].clone()
    for _ in range(iters):
        d = X.pow(2).sum(-1, keepdim=True) - 2*(X @ C.T) + C.pow(2).sum(-1)
        a = d.argmin(1)
        for s in range(S):
            m = (a == s)
            if m.any(): C[s] = X[m].mean(0)
    return C

def omp_ls(X, D, K):
    n = X.shape[0]
    sel = torch.zeros(n, K, dtype=torch.long, device=X.device)
    res = X.clone()
    Dn2 = (D*D).sum(-1).clamp_min(1e-8)
    for k in range(K):
        score = (res @ D.T).pow(2) / Dn2
        if k > 0: score.scatter_(1, sel[:, :k], -1.0)
        sel[:, k] = score.argmax(1)
        A = D[sel[:, :k+1]]
        AtA = A @ A.transpose(1, 2) + 1e-6*torch.eye(k+1, device=X.device)
        w = torch.linalg.solve(AtA, A @ X.unsqueeze(-1))
        rec = (A * w).sum(1)
        res = X - rec
    return rec

def softmax_rec(X, Bm, K=4, tau=0.1):
    xn = F.normalize(X, dim=-1); bn = F.normalize(Bm, dim=-1)
    sc = xn @ bn.T
    tv, ti = sc.topk(K, dim=-1)
    w = torch.softmax(tv / tau, dim=-1)
    return (Bm[ti] * w.unsqueeze(-1)).sum(1)

def assign_ls1(R, C):
    return ((R @ C.T).pow(2) / (C*C).sum(-1).clamp_min(1e-8)).argmax(1)

def rvq_fit(X, S, stages, iters=30):
    Cs = []; R = X.clone()
    for t in range(stages):
        C = km(R, S, iters, seed=100+t)
        sel = assign_ls1(R, C)
        w = (R * C[sel]).sum(-1) / (C[sel]*C[sel]).sum(-1).clamp_min(1e-8)
        R = R - w[:, None] * C[sel]
        Cs.append(C)
    return Cs

def rvq_rec(X, Cs):
    R = X.clone(); rec = torch.zeros_like(X)
    for C in Cs:
        sel = assign_ls1(R, C)
        w = (R * C[sel]).sum(-1) / (C[sel]*C[sel]).sum(-1).clamp_min(1e-8)
        rec = rec + w[:, None] * C[sel]
        R = X - rec
    return rec

def pq_rec(Xtr, Xte, nchunk=8, S=256, iters=25, ls=False):
    d = Xtr.shape[1]; cd = d // nchunk
    parts = []
    for c in range(nchunk):
        sl = slice(c*cd, (c+1)*cd)
        C = km(Xtr[:, sl].contiguous(), S, iters, seed=7+c)
        Xc = Xte[:, sl].contiguous()
        if ls:
            sel = assign_ls1(Xc, C)
            w = (Xc * C[sel]).sum(-1) / (C[sel]*C[sel]).sum(-1).clamp_min(1e-8)
            parts.append(w[:, None] * C[sel])
        else:
            dd = Xc.pow(2).sum(-1, keepdim=True) - 2*(Xc @ C.T) + (C*C).sum(-1)
            parts.append(C[dd.argmin(1)])
    return torch.cat(parts, dim=1)

rows = {'K': {}, 'V': {}}
for li in FULL_LAYERS:
    for tag, store, B in (('K', K_all, BK), ('V', V_all, BV)):
        bi = FULL_LAYERS.index(li)
        res_h = []
        for h in range(2):
            Xtr = torch.cat([t[h] for t in store[li][:args.n_tr]], 0).float()
            Xte = store[li][-1][h].float()
            o = {}
            o['cur(S64K4sw)'] = rel(Xte, softmax_rec(Xte, B[bi][h]))
            C64 = km(Xtr, 64)
            o['km64K4'] = rel(Xte, omp_ls(Xte, C64, 4))
            o['km64K8'] = rel(Xte, omp_ls(Xte, C64, 8))
            C256 = km(Xtr, 256)
            o['km256K4'] = rel(Xte, omp_ls(Xte, C256, 4))
            Cs = rvq_fit(Xtr, 64, 6)
            for st in (2, 3, 4, 6):
                o[f'rvq64x{st}'] = rel(Xte, rvq_rec(Xte, Cs[:st]))
            o['pq8x256'] = rel(Xte, pq_rec(Xtr, Xte, 8, 256, 25, False))
            o['pq8x256ls'] = rel(Xte, pq_rec(Xtr, Xte, 8, 256, 25, True))
            res_h.append(o)
            del Xtr, Xte, C64, C256, Cs
        rows[tag][f'L{li}'] = {k: round(statistics.mean([x[k] for x in res_h]), 4) for k in res_h[0]}
        print(f'[{tag}] L{li}', json.dumps(rows[tag][f'L{li}']), flush=True)

json.dump({'rows': rows}, open('/root/autodl-tmp/paa_diag3_report.json', 'w'), indent=2)
print('PAA_DIAG3_DONE', flush=True)
