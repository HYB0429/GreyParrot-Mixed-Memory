import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys,json,gc
import torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v12 import PAALookupFusionV12
from greyparrot.paa_v12_backward import prefill_exact_fused_train

torch.manual_seed(0);dev='cuda'
pc=PAATableConfig(d_model=768,n_heads=12,window=64,basis_slots=64,top_k=2,groups=4,fallback_threshold=1e9,recon_weight=1.0,internal_norm=True,use_rel_pos=True)
r=[]
for T in [1024,4096,8192]:
 for kind in ['paa12_C256','triton_custom']:
  torch.cuda.empty_cache();m=PAALookupFusionV12(pc,train_chunk=256,prefill_chunk=512).cuda().train();x=torch.randn(1,T,768,device=dev,requires_grad=True)
  def fn():
   m.zero_grad(set_to_none=True);x.grad=None
   with torch.autocast('cuda',dtype=torch.bfloat16):
    y=m(x) if kind=='paa12_C256' else prefill_exact_fused_train(m,x)
    loss=y.float().square().mean()+m.last_aux_loss.float()
   loss.backward()
  for _ in range(2):fn()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
  for _ in range(5):fn()
  b.record();torch.cuda.synchronize();ms=a.elapsed_time(b)/5
  r.append(dict(T=T,kind=kind,ms=round(ms,3),mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
  print(r[-1],flush=True)
  del m,x;gc.collect()
json.dump(r,open('/tmp/paa12_backward_bench.json','w'),indent=2)
