import os, sys, json, time, gc, gzip, math, argparse, random
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from transformers.cache_utils import DynamicCache
import transformers.models.qwen3_5.modeling_qwen3_5 as q35mod

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=1200)
ap.add_argument('--lr_lora', type=float, default=3e-4)
ap.add_argument('--lr_basis', type=float, default=3e-4)
ap.add_argument('--lora_r', type=int, default=16)
ap.add_argument('--lora_alpha', type=float, default=32.0)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--eval_n', type=int, default=4)
ap.add_argument('--eval_every', type=int, default=100)
ap.add_argument('--init_basis', type=str, default='/root/autodl-tmp/qwen35_08b_paa_basis_trained_v2.pt')
ap.add_argument('--save', type=str, default='/root/autodl-tmp/qwen35_08b_paa_lora_joint.pt')
ap.add_argument('--bench_only', action='store_true')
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

# ---------------- LoRA wrapper (fp32 math inside, bf16 output) ----------------
LORA_ON = {'v': True}

class LoRALinear(nn.Module):
    def __init__(self, orig, r=16, alpha=32.0, init_std=1e-3):
        super().__init__()
        self.orig = orig
        self.scaling = alpha / r
        of, inf = orig.weight.shape
        self.lora_A = nn.Parameter(torch.randn(inf, r, device=orig.weight.device, dtype=torch.float32) * init_std)
        self.lora_B = nn.Parameter(torch.zeros(r, of, device=orig.weight.device, dtype=torch.float32))
        orig.weight.requires_grad_(False)
        if orig.bias is not None:
            orig.bias.requires_grad_(False)

    def forward(self, x):
        out = self.orig(x)
        if not LORA_ON['v']:
            return out
        if x.dtype != torch.float32:
            xf = x.float()
            delta = (xf @ self.lora_A @ self.lora_B) * self.scaling
            out = out + delta.to(out.dtype)
        else:
            out = out + (x @ self.lora_A @ self.lora_B) * self.scaling
        return out

lora_names = []
for mname, module in list(model.named_modules()):
    for cn, ch in list(module.named_children()):
        if cn in ('q_proj', 'k_proj', 'v_proj', 'o_proj') and isinstance(ch, nn.Linear):
            setattr(module, cn, LoRALinear(ch, r=args.lora_r, alpha=args.lora_alpha))
            lora_names.append(f'{mname}.{cn}')
lora_params = [p for n, p in model.named_parameters() if 'lora_' in n]
print(f'[lora] wrapped {len(lora_names)} layers, trainable {sum(p.numel() for p in lora_params)} params: {lora_names[:4]}...', flush=True)

# ---------------- basis (trainable) ----------------
print('[basis] init from', args.init_basis, flush=True)
bp = torch.load(args.init_basis, map_location='cpu', weights_only=False)
BK_p = nn.Parameter(bp['basis_K_post_perlayer'].float().cuda())
BV_p = nn.Parameter(bp['basis_V_perlayer'].float().cuda())
basis_params = [BK_p, BV_p]
TOP_K, TAU = 4, 0.1
PAA_ON = {'v': True}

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

sdpa_fn = q35mod.ALL_ATTENTION_FUNCTIONS['sdpa']
def attn_int(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if PAA_ON['v'] and module.layer_idx in FULL_LAYERS:
        bi = FULL_LAYERS.index(module.layer_idx)
        key = encode_rec(key, BK_p[bi])
        value = encode_rec(value, BV_p[bi])
    return sdpa_fn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
q35mod.ALL_ATTENTION_FUNCTIONS['sdpa'] = attn_int
print('[load] done, GPU mem %.2fGB' % (torch.cuda.memory_allocated() / 1024**3), flush=True)

# ---------------- data ----------------
def load_pool(seq_len, max_texts=10000):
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

t0d = time.time()
pool = load_pool(args.seq)
print('[data] pool', tuple(pool.shape), f'built in {time.time()-t0d:.1f}s', flush=True)
train_pool, eval_pool = pool[:-args.eval_n], pool[-args.eval_n:]
EMB_W32 = [None]

def chunked_ce(h, y, chunk=128):
    if EMB_W32[0] is None:
        EMB_W32[0] = model.embed_tokens.weight.detach().float()
    hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
    n = yf.numel(); tot = 0.0
    for a in range(0, n, chunk):
        lg = torch.matmul(hf[a:a+chunk].float(), EMB_W32[0].t())
        tot = tot + F.cross_entropy(lg, yf[a:a+chunk], reduction='sum')
        del lg
    return tot / n

@torch.no_grad()
def eval_ce(use_paa, use_lora=True, limit=None):
    PAA_ON['v'] = use_paa
    LORA_ON['v'] = use_lora
    model.eval()
    tot, cnt = 0.0, 0
    ev = eval_pool if limit is None else eval_pool[:limit]
    for i in range(ev.shape[0]):
        s = ev[i]
        h = model(input_ids=s[:-1].unsqueeze(0), use_cache=False).last_hidden_state
        tot += float(chunked_ce(h, s[1:].unsqueeze(0)).item()); cnt += 1
        del h
    PAA_ON['v'] = True
    LORA_ON['v'] = True
    model.train()
    return round(tot / max(cnt, 1), 4)

v_base = eval_ce(False, False)
v_paa0 = eval_ce(True, True)
print(f'[eval-init] base(nolora,nopaa)={v_base}  lora0+paa={v_paa0}', flush=True)

if args.bench_only:
    s = train_pool[0].unsqueeze(0); x, y = s[:, :-1], s[:, 1:]
    opt = torch.optim.AdamW([{'params': lora_params, 'lr': args.lr_lora},
                             {'params': basis_params, 'lr': args.lr_basis}])
    for k in range(2):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        h = model(input_ids=x, use_cache=False).last_hidden_state
        loss = chunked_ce(h, y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(lora_params + basis_params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        print(f'[bench] step{k} {time.time()-t0:.2f}s loss={loss.item():.4f} gn={float(gn):.3f} peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GB', flush=True)
        del h
    sys.exit(0)

# ---------------- train joint ----------------
opt = torch.optim.AdamW([{'params': lora_params, 'lr': args.lr_lora},
                         {'params': basis_params, 'lr': args.lr_basis}], betas=(0.9, 0.95), weight_decay=0.0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr_lora * 0.05)
PAA_ON['v'] = True
model.train()
hist = []
rng = random.Random(1234)
t_train = time.time(); start = t_train
best_ce = 1e9; best_step = -1; best_lora = None; best_bk = None; best_bv = None
for step in range(args.steps):
    idx = rng.randrange(train_pool.shape[0])
    s = train_pool[idx].unsqueeze(0)
    x, y = s[:, :-1], s[:, 1:]
    opt.zero_grad(set_to_none=True)
    h = model(input_ids=x, use_cache=False).last_hidden_state
    loss = chunked_ce(h, y)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(lora_params + basis_params, 1.0)
    opt.step(); sched.step()
    del h
    if step % args.eval_every == 0 or step == args.steps - 1:
        ce = eval_ce(True, True, limit=4)
        hist.append({'step': step, 'loss': round(float(loss.item()), 4), 'eval_paa_ce': ce,
                     'lr_lora': round(opt.param_groups[0]['lr'], 7), 'lr_basis': round(opt.param_groups[1]['lr'], 7),
                     'sec': round(time.time() - start, 1)})
        print('[train]', json.dumps(hist[-1]), flush=True)
        if ce < best_ce:
            best_ce, best_step = ce, step
            best_lora = {n: p.detach().clone() for n, p in model.named_parameters() if 'lora_' in n}
            best_bk, best_bv = BK_p.detach().clone(), BV_p.detach().clone()
train_sec = round(time.time() - t_train, 1)
print(f'[best] step={best_step} ce={best_ce}', flush=True)

# restore best state
with torch.no_grad():
    for n, p in model.named_parameters():
        if 'lora_' in n and n in best_lora:
            p.copy_(best_lora[n])
    BK_p.copy_(best_bk); BV_p.copy_(best_bv)

# final eval on full eval_pool
final_paa = eval_ce(True, True)
final_base_lora = eval_ce(False, True)
final_base = eval_ce(False, False)
print(f'[eval-after] base={final_base}  lora_noPAA={final_base_lora}  lora+PAA={final_paa}  best_step={best_step}  train_sec={train_sec}', flush=True)

# save
out = {k: v for k, v in bp.items() if not torch.is_tensor(v)}
out['basis_K_post_perlayer'] = BK_p.detach().float().cpu().to(torch.float16)
out['basis_V_perlayer'] = BV_p.detach().float().cpu().to(torch.float16)
lora_sd = {n: p.detach().float().cpu() for n, p in model.named_parameters() if 'lora_' in n}
out['lora_state_dict'] = lora_sd
out['lora_config'] = {'r': args.lora_r, 'alpha': args.lora_alpha, 'targets': lora_names}
out['train_info'] = {'steps': args.steps, 'lr_lora': args.lr_lora, 'lr_basis': args.lr_basis, 'seq': args.seq,
                     'train_sec': train_sec, 'base_ce': final_base, 'lora_noPAA_ce': final_base_lora,
                     'paa_before_ce': v_paa0, 'lora_paa_ce': final_paa, 'best_step': best_step,
                     'best_eval_ce': best_ce, 'hist': hist}
torch.save(out, args.save)
print('[save]', args.save, flush=True)

# generation checks
@torch.no_grad()
def gen(prompt, use_paa, max_new=64):
    PAA_ON['v'] = use_paa
    model.eval()
    s = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok(s, add_special_tokens=False)['input_ids']], device='cuda')
    cache = DynamicCache(config=TEXT_CFG)
    out = model(input_ids=ids, cache=cache, use_cache=True)
    last = out.last_hidden_state[:, -1, :]
    res = []
    for _ in range(max_new):
        nxt = int(torch.argmax(torch.matmul(last, model.embed_tokens.weight.t()).float(), dim=-1).item())
        if nxt in (248044, 248046): break
        res.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device='cuda'), cache=cache, use_cache=True)
        last = out.last_hidden_state[:, -1, :]
    PAA_ON['v'] = True
    return tok.decode(res)

prompts = ['你好！请简单介绍一下你自己，并算一下 37 加 58 等于多少。', '把“失败是成功之母”翻译成英文，并简单解释它的意思。']
gens = {'lora_only': [gen(p, False) for p in prompts], 'lora_paa': [gen(p, True) for p in prompts]}
for k, v in gens.items():
    for i, t in enumerate(v):
        print(f'[gen-{k}-{i}] {t!r}', flush=True)
json.dump({'base_ce': final_base, 'lora_noPAA_ce': final_base_lora, 'paa_before_ce': v_paa0,
           'lora_paa_ce': final_paa, 'best_step': best_step, 'best_eval_ce': best_ce, 'hist': hist, 'gen': gens},
          open('/root/autodl-tmp/train_lora_basis_report_v3.json', 'w'), ensure_ascii=False, indent=2)
print('TRAIN_LORA_BASIS_DONE', flush=True)
