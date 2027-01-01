import os, sys, json, time, gzip, argparse
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', type=str, required=True)
ap.add_argument('--eval_n', type=int, default=32)
ap.add_argument('--max_texts', type=int, default=10000)
ap.add_argument('--diag', action='store_true')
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
for n, p in model.named_parameters():
    p.requires_grad_(False)

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
has_lora = 'lora_state_dict' in ck and len(ck['lora_state_dict']) > 0

class LoRALinear(nn.Module):
    def __init__(self, orig, r=16, alpha=32.0):
        super().__init__()
        self.orig = orig
        self.scaling = alpha / r
        of, inf = orig.weight.shape
        self.lora_A = nn.Parameter(torch.zeros(inf, r, device=orig.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(r, of, device=orig.weight.device, dtype=torch.float32))
    def forward(self, x):
        out = self.orig(x)
        xf = x.float()
        delta = (xf @ self.lora_A @ self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

if has_lora:
    lcfg = ck.get('lora_config', {'r': 16, 'alpha': 32.0})
    for mname, module in list(model.named_modules()):
        for cn, ch in list(module.named_children()):
            if cn in ('q_proj', 'k_proj', 'v_proj', 'o_proj') and isinstance(ch, nn.Linear):
                setattr(module, cn, LoRALinear(ch, r=lcfg['r'], alpha=lcfg['alpha']))
    sd = ck['lora_state_dict']
    with torch.no_grad():
        for n, p in model.named_parameters():
            if 'lora_' in n and n in sd:
                p.copy_(sd[n].to(p.dtype).cuda())
    print(f'[lora] loaded {len(sd)} tensors r={lcfg["r"]}', flush=True)

BK = ck['basis_K_post_perlayer'].float().cuda()
BV = ck['basis_V_perlayer'].float().cuda()
TOP_K, TAU = 4, 0.1
PAA_ON = {'v': False}
LORA_ON = {'v': has_lora}
DIAG = {'on': False, 'stats': {}}

def encode_rec(x, b):
    xf = x.float()
    xn, bn = F.normalize(xf, dim=-1), F.normalize(b, dim=-1)
    sc = torch.matmul(xn, bn.transpose(-1, -2))
    topv, topi = sc.topk(TOP_K, dim=-1)
    w = torch.softmax(topv / TAU, dim=-1)
    recs = []
    for g in range(x.shape[1]):
        Bs = b[g][topi[:, g]]
        recs.append((w[:, g].unsqueeze(-1) * Bs).sum(-2))
    return torch.stack(recs, dim=1).to(x.dtype), topi

# patch LoRA gating via forward wrapper? add global flag handling by monkeypatching module forward when diag off
# (keep simple: LoRA always on if loaded; base_ce computed with lora disabled needs toggle)
if has_lora:
    _orig_fwd = LoRALinear.forward
    def lora_fwd(self, x):
        if not LORA_ON['v']:
            return self.orig(x)
        out = self.orig(x)
        xf = x.float()
        delta = (xf @ self.lora_A @ self.lora_B) * self.scaling
        return out + delta.to(out.dtype)
    LoRALinear.forward = lora_fwd

sdpa_fn = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']
def attn_int(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if module.layer_idx in FULL_LAYERS:
        bi = FULL_LAYERS.index(module.layer_idx)
        use_paa = PAA_ON['v']
        k2 = encode_rec(key, BK[bi])[0] if use_paa else key
        v2 = encode_rec(value, BV[bi])[0] if use_paa else value
        if DIAG['on']:
            with torch.no_grad():
                krec, topi = encode_rec(key, BK[bi])
                vrec, _ = encode_rec(value, BV[bi])
                kf = key.float(); vf = value.float()
                ln = kf.norm(dim=-1).clamp_min(1e-6)
                relk = (kf - krec.float()).norm(dim=-1) / ln
                relv = (vf - vrec.float()).norm(dim=-1) / vf.norm(dim=-1).clamp_min(1e-6)
                # attention output error exact vs rec
                o_ex, _ = sdpa_fn(module, query, key, value, attention_mask, dropout=0.0, scaling=scaling, **kwargs)
                o_rc, _ = sdpa_fn(module, query, krec, vrec, attention_mask, dropout=0.0, scaling=scaling, **kwargs)
                orel = (o_ex.float() - o_rc.float()).norm() / o_ex.float().norm().clamp_min(1e-6)
                cnt = torch.bincount(topi.reshape(-1), minlength=BK.shape[2]).float()
                p = cnt / cnt.sum().clamp_min(1)
                ent = float(-(p[p > 0] * p[p > 0].log()).sum())
                st = DIAG['stats'].setdefault(bi, {'relk': [], 'relv': [], 'relk_last': [], 'orel': [], 'ent': [],
                                                   'kcos': []})
                st['relk'].append(float(relk.mean())); st['relv'].append(float(relv.mean()))
                st['relk_last'].append(float(relk[:, :, -32:].mean()))
                st['orel'].append(float(orel)); st['ent'].append(ent)
        return sdpa_fn(module, query, k2, v2, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    return sdpa_fn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_int
print('[loaded] ckpt', args.ckpt, 'has_lora', has_lora, flush=True)

# ---------- data: fixed held-out tail seqs ----------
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
print('[data] total seqs', all_seqs.shape, f'built in {time.time()-t0:.1f}s', flush=True)
eval_seqs = all_seqs[-args.eval_n:]
EMB = [None]
def chunked_ce(h, y, chunk=128):
    if EMB[0] is None: EMB[0] = model.embed_tokens.weight.detach().float()
    hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
    tot = 0.0
    for a in range(0, yf.numel(), chunk):
        lg = torch.matmul(hf[a:a+chunk].float(), EMB[0].t())
        tot = tot + F.cross_entropy(lg, yf[a:a+chunk], reduction='sum')
        del lg
    return tot / yf.numel()

@torch.no_grad()
def eval_ce(use_paa, use_lora):
    PAA_ON['v'] = use_paa; LORA_ON['v'] = use_lora
    model.eval(); tot, cnt = 0.0, 0
    for i in range(eval_seqs.shape[0]):
        s = eval_seqs[i]
        h = model(input_ids=s[:-1].unsqueeze(0), use_cache=False).last_hidden_state
        tot += float(chunked_ce(h, s[1:].unsqueeze(0)).item()); cnt += 1
        del h
    PAA_ON['v'] = False; LORA_ON['v'] = has_lora
    return round(tot / max(cnt, 1), 4)

res = {'ckpt': args.ckpt, 'eval_n': args.eval_n}
res['base'] = eval_ce(False, False)
print('[eval] base', res['base'], flush=True)
if has_lora:
    res['lora_only'] = eval_ce(False, True)
    print('[eval] lora_only', res['lora_only'], flush=True)
res['paa_only'] = eval_ce(True, False)
res['lora_paa'] = eval_ce(True, True)
print('[eval] paa_only(no lora)', res['paa_only'], ' lora+paa', res['lora_paa'], flush=True)

if args.diag:
    DIAG['on'] = True; DIAG['stats'] = {}
    PAA_ON['v'] = True; LORA_ON['v'] = has_lora
    s = eval_seqs[0]
    with torch.no_grad():
        _ = model(input_ids=s[:-1].unsqueeze(0), use_cache=False)
    DIAG['on'] = False; PAA_ON['v'] = False
    import statistics
    diag = {}
    for bi in sorted(DIAG['stats']):
        st = DIAG['stats'][bi]
        diag[f'L{FULL_LAYERS[bi]}'] = {
            'rel_err_k': round(statistics.mean(st['relk']), 4),
            'rel_err_v': round(statistics.mean(st['relv']), 4),
            'rel_err_k_last32': round(statistics.mean(st['relk_last']), 4),
            'rel_err_attn_out': round(statistics.mean(st['orel']), 4),
            'slot_entropy': round(statistics.mean(st['ent']), 3),
        }
    res['diag'] = diag
    for k, v in diag.items(): print('[diag]', k, json.dumps(v), flush=True)

json.dump(res, open('/root/autodl-tmp/eval_diag_report.json', 'w'), ensure_ascii=False, indent=2)
print('EVAL_DIAG_DONE', flush=True)
