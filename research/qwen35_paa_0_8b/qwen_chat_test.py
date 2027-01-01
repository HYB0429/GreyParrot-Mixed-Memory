import json, time, torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from transformers.cache_utils import DynamicCache

DIR = '/root/autodl-tmp/qwen35_08b'
ST = DIR + '/model.safetensors-00001-of-00001.safetensors'
FULL_CFG = json.load(open(DIR + '/config.json'))
TEXT_CFG = Qwen3_5TextConfig(**FULL_CFG['text_config'])
TEXT_CFG._attn_implementation = 'sdpa'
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
print('MODEL_LOADED', flush=True)

EOS = {248044, 248046}

@torch.no_grad()
def chat(prompt, max_new=120, thinking=False):
    msgs = [{'role': 'user', 'content': prompt}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                enable_thinking=thinking)
    ids = torch.tensor([tok(s, add_special_tokens=False)['input_ids']], device='cuda')
    cache = DynamicCache(config=TEXT_CFG)
    out = model(input_ids=ids, cache=cache, use_cache=True)
    last = out.last_hidden_state[:, -1, :]
    generated, t0 = [], time.time()
    for _ in range(max_new):
        nxt = int(torch.argmax(torch.matmul(last, model.embed_tokens.weight.t()).float(), dim=-1).item())
        if nxt in EOS:
            break
        generated.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]], device='cuda'), cache=cache, use_cache=True)
        last = o.last_hidden_state[:, -1, :]
    return tok.decode(generated), round(time.time() - t0, 1)

prompts = [
    '你好！请简单介绍一下你自己，并算一下 37 加 58 等于多少。',
    '把“失败是成功之母”翻译成英文，并简单解释它的意思。',
    '用三句话解释什么是光合作用。',
]
results = []
for p in prompts:
    txt, dt = chat(p, max_new=140, thinking=False)
    print('=' * 20, flush=True)
    print('PROMPT:', p, flush=True)
    print('REPLY(', dt, 's):', repr(txt), flush=True)
    print('TEXT:\n' + txt, flush=True)
    results.append({'prompt': p, 'reply': txt, 'sec': dt})
json.dump(results, open('/root/autodl-tmp/qwen_chat_test.json', 'w'), ensure_ascii=False, indent=2)
print('CHAT_TEST_DONE', flush=True)
