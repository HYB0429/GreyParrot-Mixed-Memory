import os, sys, json, time, gzip, argparse
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', type=str, default='/root/autodl-tmp/qwen35_08b_paa_lora_joint_v3.pt')
ap.add_argument('--eval_n', type=int, default=8)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--max_texts', type=int, default=10000)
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
BK = ck['basis_K_post_perlayer'].float().cuda()
BV = ck['basis_V_perlayer'].float().cuda()
TOP_K, TAU = 4, 0.1
MODE = {'win': None}   # None = 基座(sdpa原路径); int = 窗口 W (>=T 表示全精确)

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
    return torch.stack(recs, dim=1).to(x.dtype)

base_sdpa = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']

def window_attn(module, query, key, value, scaling, W, krec, vrec):
    B, Hq, T, dh = query.shape
    ng = Hq // key.shape[1]
    K = key.repeat_interleave(ng, dim=1)
    V = value.repeat_interleave(ng, dim=1)
    Kr = krec.repeat_interleave(ng, dim=1)
    Vr = vrec.repeat_interleave(ng, dim=1)
    jj = torch.arange(T, device=query.device)
    outs = []
    for a in range(0, T, W):
        b = min(a + W, T)
        if a > 0:
            Km = torch.cat([Kr[:, :, :a], K[:, :, a:]], dim=2)
            Vm = torch.cat([Vr[:, :, :a], V[:, :, a:]], dim=2)
        else:
            Km, Vm = K, V
        tt = torch.arange(a, b, device=query.device)
        mask = jj[None, :] <= tt[:, None]            # (W, T) True = attend
        out = F.scaled_dot_product_attention(
            query[:, :, a:b], Km, Vm, attn_mask=mask[None, None], scale=scaling, dropout_p=0.0)
        outs.append(out)
    out = torch.cat(outs, dim=2)                     # (B,H,T,dh)
    return out.transpose(1, 2).contiguous(), None    # (B,T,H,dh)

def attn_int(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    W = MODE['win']
    if W is not None and module.layer_idx in FULL_LAYERS:
        bi = FULL_LAYERS.index(module.layer_idx)
        krec = encode_rec(key, BK[bi])
        vrec = encode_rec(value, BV[bi])
        return window_attn(module, query, key, value, scaling, W, krec, vrec)
    return base_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)

q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_int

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
eval_seqs = all_seqs[-args.eval_n:]
print('[data]', tuple(all_seqs.shape), f'{time.time()-t0:.1f}s', flush=True)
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
def eval_ce(W):
    MODE['win'] = W
    model.eval(); tot, cnt = 0.0, 0
    t1 = time.time()
    for i in range(eval_seqs.shape[0]):
        s = eval_seqs[i]
        h = model(input_ids=s[:-1].unsqueeze(0), use_cache=False).last_hidden_state
        tot += float(chunked_ce(h, s[1:].unsqueeze(0)).item()); cnt += 1
        del h
    MODE['win'] = None
    print(f'[eval] W={W} ce={tot/max(cnt,1):.4f} ({time.time()-t1:.1f}s)', flush=True)
    return round(tot / max(cnt, 1), 4)

res = {'ckpt': args.ckpt, 'eval_n': args.eval_n}
res['base_sdpa'] = eval_ce(None)
for W in (512, 128, 64, 32, 16, 8):
    res[f'W{W}'] = eval_ce(W)
for k, v in res.items(): print(k, v, flush=True)
json.dump(res, open('/root/autodl-tmp/eval_window_report.json', 'w'), ensure_ascii=False, indent=2)
print('EVAL_WINDOW_DONE', flush=True)
