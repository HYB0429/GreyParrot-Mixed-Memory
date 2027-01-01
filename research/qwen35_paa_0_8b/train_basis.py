import os, sys, json, time, gc, gzip, math, argparse
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=200)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--eval_n', type=int, default=4)
ap.add_argument('--max_new', type=int, default=64)
ap.add_argument('--eval_every', type=int, default=20)
ap.add_argument('--save', type=str, default='/root/autodl-tmp/qwen35_08b_paa_basis_trained.pt')
ap.add_argument('--bench_only', action='store_true')
ap.add_argument('--init', type=str, default='')
args = ap.parse_args()

DIR = '/root/autodl-tmp/qwen35_08b'
ST = DIR + '/model.safetensors-00001-of-00001.safetensors'
FULL_CFG = json.load(open(DIR + '/config.json'))
TEXT_CFG = Qwen3_5TextConfig(**FULL_CFG['text_config'])
TEXT_CFG._attn_implementation = 'sdpa'
FULL_LAYERS = [i for i, lt in enumerate(TEXT_CFG.layer_types) if lt == 'full_attention']
tok = AutoTokenizer.from_pretrained(DIR)

print('[load] model bf16...', flush=True)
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
print('[load] done, GPU mem %.2fGB' % (torch.cuda.memory_allocated() / 1024**3), flush=True)

_bp_src = args.init if args.init else '/root/autodl-tmp/qwen35_08b_paa_basis.pt'
print('[basis] init from', _bp_src, flush=True)
bp = torch.load(_bp_src, map_location='cpu', weights_only=False)
BK_p = nn.Parameter(bp['basis_K_post_perlayer'].float().cuda())
BV_p = nn.Parameter(bp['basis_V_perlayer'].float().cuda())
TOP_K, TAU = 4, 0.1
PAA_ON = {'v': True}

def encode_rec(x, b):
    xf = x.float()
    xn, bn = F.normalize(xf, dim=-1), F.normalize(b, dim=-1)
    sc = torch.matmul(xn, bn.transpose(-1, -2))            # (B,G,T,S)
    topv, topi = sc.topk(TOP_K, dim=-1)
    w = torch.softmax(topv / TAU, dim=-1)                   # (B,G,T,K)
    recs = []
    for g in range(x.shape[1]):
        Bs = b[g][topi[:, g]]                               # (B,T,K,D)
        recs.append((w[:, g].unsqueeze(-1) * Bs).sum(-2))
    return torch.stack(recs, dim=1).to(x.dtype)

sdpa_fn = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']
def attn_int(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if PAA_ON['v'] and module.layer_idx in FULL_LAYERS:
        bi = FULL_LAYERS.index(module.layer_idx)
        key = encode_rec(key, BK_p[bi])
        value = encode_rec(value, BV_p[bi])
    return sdpa_fn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_int

# ---------------- data ----------------
def load_pool(seq_len, max_seqs=400, max_texts=1500):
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
        if len(seqs) >= max_seqs: break
    return torch.tensor(seqs[:max_seqs], dtype=torch.long, device='cuda')

pool = load_pool(args.seq, max_seqs=240)
print('[data] pool', tuple(pool.shape), flush=True)
train_pool, eval_pool = pool[4:], pool[:args.eval_n]

EMB_W32 = None

def chunked_ce(h, y, chunk=128, reduction='mean'):
    global EMB_W32
    if EMB_W32 is None:
        EMB_W32 = model.embed_tokens.weight.detach().float()
    hf = h.reshape(-1, h.shape[-1])
    yf = y.reshape(-1)
    n = yf.numel()
    tot = 0.0
    for a in range(0, n, chunk):
        lg = torch.matmul(hf[a:a+chunk].float(), EMB_W32.t())
        l = F.cross_entropy(lg, yf[a:a+chunk], reduction='sum')
        tot = tot + l
        del lg
    return tot / n

@torch.no_grad()
def eval_ce(use_paa, limit=None):
    PAA_ON['v'] = use_paa
    model.eval()
    tot, cnt = 0.0, 0
    ev = eval_pool if limit is None else eval_pool[:limit]
    for i in range(ev.shape[0]):
        s = ev[i]
        h = model(input_ids=s[:-1].unsqueeze(0), use_cache=False).last_hidden_state
        tot += float(chunked_ce(h, s[1:].unsqueeze(0)).item())
        cnt += 1
        del h
    PAA_ON['v'] = True
    model.train()
    return round(tot / max(cnt, 1), 4)

v0 = eval_ce(False)
v1 = eval_ce(True)
print(f'[eval] base_ce={v0}  paa_ce(before)={v1}  gap={v1-v0:+.4f}', flush=True)

if args.bench_only:
    s = train_pool[0].unsqueeze(0)
    x, y = s[:, :-1], s[:, 1:]
    opt = torch.optim.AdamW([BK_p, BV_p], lr=args.lr)
    torch.cuda.reset_peak_memory_stats()
    for k in range(2):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        h = model(input_ids=x, use_cache=False).last_hidden_state
        loss = chunked_ce(h, y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([BK_p, BV_p], 1.0)
        opt.step()
        torch.cuda.synchronize()
        print(f'[bench] step{k} {time.time()-t0:.2f}s loss={loss.item():.4f} gnorm={float(gn):.3f} peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GB', flush=True)
    sys.exit(0)

# ---------------- train ----------------
opt = torch.optim.AdamW([BK_p, BV_p], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
PAA_ON['v'] = True
model.train()
hist = []
t_train = time.time()
best = 1e9
import random
rng = random.Random(1234)
start = time.time()
for step in range(args.steps):
    idx = rng.randrange(train_pool.shape[0])
    s = train_pool[idx].unsqueeze(0)
    x, y = s[:, :-1], s[:, 1:]
    opt.zero_grad(set_to_none=True)
    h = model(input_ids=x, use_cache=False).last_hidden_state
    loss = chunked_ce(h, y)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_([BK_p, BV_p], 1.0)
    opt.step()
    sched.step()
    if step % args.eval_every == 0 or step == args.steps - 1:
        ce = eval_ce(True, limit=2)
        hist.append({'step': step, 'loss': round(float(loss.item()), 4), 'eval_paa_ce': ce,
                     'lr': round(opt.param_groups[0]['lr'], 6), 'sec': round(time.time() - start, 1)})
        print('[train]', json.dumps(hist[-1]), flush=True)
        if ce < best:
            best = ce
    del h

train_sec = round(time.time() - t_train, 1)
PAA_ON['v'] = True
model.eval()
final_paa = eval_ce(True)
final_base = eval_ce(False)
print(f'[eval-after] base_ce={final_base}  paa_ce(after)={final_paa}  gap={final_paa-final_base:+.4f}  train_sec={train_sec}', flush=True)

# save trained basis
out = {k: v for k, v in bp.items() if not torch.is_tensor(v)}
out['basis_K_post_perlayer'] = BK_p.detach().float().cpu().to(torch.float16)
out['basis_V_perlayer'] = BV_p.detach().float().cpu().to(torch.float16)
out['train_info'] = {'steps': args.steps, 'lr': args.lr, 'seq': args.seq, 'train_sec': train_sec,
                     'base_ce': final_base, 'paa_ce_before': v1, 'paa_ce_after': final_paa, 'hist': hist}
torch.save(out, args.save)
print('[save]', args.save, flush=True)

# generation sanity check with trained basis
@torch.no_grad()
def gen(prompt, use_paa, max_new=48):
    PAA_ON['v'] = use_paa
    model.eval()
    msgs = [{'role': 'user', 'content': prompt}]
    st = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok(st, add_special_tokens=False)['input_ids']], device='cuda')
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache(config=TEXT_CFG)
    o = model(input_ids=ids, cache=cache, use_cache=True)
    last = o.last_hidden_state[:, -1, :].float()
    out_ids = []
    for _ in range(max_new):
        nxt = int(torch.argmax(torch.matmul(last, model.embed_tokens.weight.float().t()), dim=-1).item())
        if nxt in (248044, 248046): break
        out_ids.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]], device='cuda'), cache=cache, use_cache=True)
        last = o.last_hidden_state[:, -1, :].float()
    PAA_ON['v'] = True
    return tok.decode(out_ids)

prompts = ['你好！请简单介绍一下你自己，并算一下 37 加 58 等于多少。', '把“失败是成功之母”翻译成英文，并简单解释它的意思。']
gens = {'base': [gen(p, False) for p in prompts], 'paa_trained': [gen(p, True) for p in prompts]}
for k, v in gens.items():
    for i, t in enumerate(v):
        print(f'[gen-{k}-{i}] {t!r}', flush=True)
json.dump({'base_ce': final_base, 'paa_ce_before': v1, 'paa_ce_after': final_paa, 'hist': hist,
           'gen': gens}, open('/root/autodl-tmp/train_basis_report.json', 'w'), ensure_ascii=False, indent=2)
print('TRAIN_BASIS_DONE', flush=True)
