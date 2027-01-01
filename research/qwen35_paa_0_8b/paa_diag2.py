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
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--max_texts', type=int, default=10000)
args = ap.parse_args()

DIR = '/root/autodl-tmp/qwen35_08b'
ST = DIR + '/model.safetensors-00001-of-00001.safetensors'
FULL_CFG = json.load(open(DIR + '/config.json'))
TEXT_CFG = Qwen3_5TextConfig(**FULL_CFG['text_config'])
TEXT_CFG._attn_implementation = 'sdpa'
FULL_LAYERS = [i for i, lt in enumerate(TEXT_CFG.layer_types) if lt == 'full_attention']
ROT = int(TEXT_CFG.head_dim * TEXT_CFG.rope_parameters['partial_rotary_factor'])
print('full layers', FULL_LAYERS, 'head_dim', TEXT_CFG.head_dim, 'rotary_dim', ROT, flush=True)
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
for n, p in model.named_parameters():
    p.requires_grad_(False)

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
BK = ck['basis_K_post_perlayer'].float().cuda()
BV = ck['basis_V_perlayer'].float().cuda()
print('BK', tuple(BK.shape), 'BV', tuple(BV.shape), flush=True)
S = BK.shape[2]
KTOP, TAU = 4, 0.1

# ---------------- capture hooks ----------------
CAP = {'on': False, 'pre': [], 'cnt': [0], 'kv': {}}
_orig_rope = q35mod.apply_rotary_pos_emb

def rope_wrap(q, k, cos, sin, unsqueeze_dim=1):
    if CAP['on']:
        c = CAP['cnt'][0]; CAP['cnt'][0] = c + 1
        if c < len(FULL_LAYERS):
            CAP['pre'].append(k.detach().float().clone())
    return _orig_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

q35mod.apply_rotary_pos_emb = rope_wrap
_base_sdpa = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']

def attn_cap(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if CAP['on'] and module.layer_idx in FULL_LAYERS:
        CAP['kv'].setdefault(module.layer_idx, []).append(
            (key.detach().float().clone(), value.detach().float().clone()))
    return _base_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)

q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_cap

# ---------------- data ----------------
def build_seqs(seq_len, max_texts):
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

t0 = time.time()
all_seqs = build_seqs(args.seq, args.max_texts)
print('[data]', tuple(all_seqs.shape), f'{time.time()-t0:.1f}s', flush=True)
eval_seqs = all_seqs[-args.n_cap:]

K_pre, K_post, V_post = {}, {}, {}
with torch.no_grad():
    for i in range(args.n_cap):
        CAP['on'] = True; CAP['cnt'][0] = 0; CAP['pre'] = []; CAP['kv'] = {}
        _ = model(input_ids=eval_seqs[i][:-1].unsqueeze(0), use_cache=False)
        CAP['on'] = False
        assert len(CAP['pre']) == len(FULL_LAYERS), len(CAP['pre'])
        for bi, li in enumerate(FULL_LAYERS):
            kp = CAP['pre'][bi]; kq, vq = CAP['kv'][li][0]
            K_pre.setdefault(li, []).append(kp[0])   # (H,T,d)
            K_post.setdefault(li, []).append(kq[0])
            V_post.setdefault(li, []).append(vq[0])
        del CAP['kv']
print('[capture] done', flush=True)

# ---------------- metrics ----------------
def rel_err(X, rec):
    return ((X - rec).pow(2).sum(-1).sqrt() / X.pow(2).sum(-1).sqrt().clamp_min(1e-8))

def rec_softmax(X, Bm):
    xn = F.normalize(X, dim=-1); bn = F.normalize(Bm, dim=-1)
    sc = xn @ bn.T
    tv, ti = sc.topk(KTOP, dim=-1)
    w = torch.softmax(tv / TAU, dim=-1)
    A = Bm[ti]
    return (A * w.unsqueeze(-1)).sum(1), ti

def ls_refit(X, A):
    K = A.shape[1]
    AtA = A @ A.transpose(1, 2) + 1e-6 * torch.eye(K, device=X.device, dtype=X.dtype)
    Atx = A @ X.unsqueeze(-1)
    w = torch.linalg.solve(AtA, Atx)
    return (A * w).sum(1)

def omp_ls(X, D, K=4):
    n = X.shape[0]
    sel = torch.full((n, K), 0, device=X.device, dtype=torch.long)
    res = X.clone()
    Dn2 = (D * D).sum(-1).clamp_min(1e-8)
    for k in range(K):
        corr = res @ D.T
        score = corr.pow(2) / Dn2
        if k > 0:
            score.scatter_(1, sel[:, :k], -1.0)
        sel[:, k] = score.argmax(1)
        A = D[sel[:, :k + 1]]
        rec = ls_refit(X, A)
        res = X - rec
    return rec

def pca_errs(X, ranks=(4, 8, 16, 32, 64, 128)):
    G = X.T @ X
    ev = torch.linalg.eigvalsh(G).flip(0).clamp_min(0)
    tot = ev.sum().clamp_min(1e-12)
    return {r: float((1 - ev[:r].sum() / tot).clamp_min(0).sqrt()) for r in ranks}

def kmeans(X, S, iters=30, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g, device=X.device)[:S]].clone()
    for _ in range(iters):
        d = X.pow(2).sum(-1, keepdim=True) - 2 * (X @ C.T) + C.pow(2).sum(-1)
        a = d.argmin(1)
        for s in range(S):
            m = (a == s)
            if m.any(): C[s] = X[m].mean(0)
    return C

def analyze(X, Bm, do_km=True):
    o = {}
    rec, ti = rec_softmax(X, Bm)
    o['cur'] = float(rel_err(X, rec).mean())
    e = X - rec
    o['err_rot_frac'] = float(e[:, :ROT].pow(2).sum() / e.pow(2).sum().clamp_min(1e-12))
    o['rot_norm_frac'] = float(X[:, :ROT].pow(2).sum() / X.pow(2).sum())
    A = Bm[ti]
    o['ls_same'] = float(rel_err(X, ls_refit(X, A)).mean())
    o['omp4_ls'] = float(rel_err(X, omp_ls(X, Bm, KTOP)).mean())
    pe = pca_errs(X)
    for r, val in pe.items(): o[f'pca{r}'] = round(val, 4)
    if do_km:
        C = kmeans(X, S)
        o['km64_omp4'] = float(rel_err(X, omp_ls(X, C, KTOP)).mean())
    return {k: round(v, 4) for k, v in o.items()}

rows = {'K_post': {}, 'K_pre': {}, 'V': {}}
for bi, li in enumerate(FULL_LAYERS):
    for tag, store, B in (('K_post', K_post, BK[bi]), ('K_pre', K_pre, BK[bi]), ('V', V_post, BV[bi])):
        per_head = []
        for h in range(store[li][0].shape[0]):
            X = torch.cat([t[h] for t in store[li]], dim=0).float()
            per_head.append(analyze(X, B[h], do_km=True))
        rows[tag][f'L{li}'] = {k: round(statistics.mean([ph[k] for ph in per_head]), 4) for k in per_head[0]}
        print(f'[{tag}] L{li}', json.dumps(rows[tag][f'L{li}']), flush=True)

# rotation-equivalence check: does a global codebook see position-dependent keys?
# measure how much K_post varies with position beyond K_pre: cos similarity decay of same-content? skip.

json.dump({'ckpt': args.ckpt, 'n_cap': args.n_cap, 'rotary_dim': ROT, 'slots': S, 'rows': rows},
          open('/root/autodl-tmp/paa_diag2_report.json', 'w'), ensure_ascii=False, indent=2)
print('PAA_DIAG2_DONE', flush=True)
