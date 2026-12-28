import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys,json,time,gc
import torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v11 import PAALookupFusionV11
from greyparrot.paa_v12 import PAALookupFusionV12, PAA12CandidateGraph
from greyparrot.paa_v11 import PAALookupFusionV11Sparse
from greyparrot.rkm3 import RKMv3,RKM3Config
from greyparrot.keybridge import PAAKeyBridge,KeyBridgeConfig


def time_fn(fn,warm=3,iters=10):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
 for _ in range(iters): fn()
 b.record();torch.cuda.synchronize();return a.elapsed_time(b)/iters

res={'prefill':[],'train':[],'graph':[],'keybridge_reference':{}}
pc=PAATableConfig(d_model=768,n_heads=12,window=64,basis_slots=64,top_k=2,groups=4,
                  fallback_threshold=1e9,recon_weight=1.0,internal_norm=True,use_rel_pos=True)
# Prefill and training default comparisons
m11=PAALookupFusionV11(pc,chunk=512).cuda().eval()
m12=PAALookupFusionV12(pc).cuda().eval()
for T in [1024,4096,8192]:
 x=torch.randn(1,T,768,device='cuda')
 for name,m in [('paa11_C512',m11),('paa12_prefill_default',m12)]:
  def f():
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): m(x)
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  ms=time_fn(f,2,8 if T<8192 else 5)
  res['prefill'].append(dict(model=name,T=T,ms=round(ms,3),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
 del x;gc.collect()
# training at T4096
m11.train();m12.train();x=torch.randn(1,4096,768,device='cuda',requires_grad=True)
for name,m in [('paa11_C512',m11),('paa12_train_default_C256',m12)]:
 def f():
  m.zero_grad(set_to_none=True);x.grad=None
  with torch.autocast('cuda',dtype=torch.bfloat16):y=m(x)
  (y.float().square().mean()+m.last_aux_loss.float()).backward()
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 ms=time_fn(f,2,5)
 res['train'].append(dict(model=name,T=4096,ms=round(ms,3),peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1)))
del x,m11;gc.collect();torch.cuda.empty_cache()

# Candidate graph from real prefill state: latency + candidate drop statistics (not quality scores).
m12.eval()
for Mx in [128,256,1024]:
 Nmax=2048
 dec=PAA12CandidateGraph(m12,B=1,Nmax=Nmax,Mx=Mx,top_m=16,allow_exact_off=True)
 x0=torch.randn(1,1000,768,device='cuda')
 with torch.no_grad(): _,st=m12.prefill(x0)
 dec.load_prefill_state(st);xin=torch.randn(1,1,768,device='cuda')
 with torch.no_grad():
  s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s):
   for _ in range(20): dec.step(xin)
  torch.cuda.current_stream().wait_stream(s)
  # 重新装载，确保 capture 后的 n 和下面计时起点可控
  dec.load_prefill_state(st)
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g): dec.step(xin)
  # 让 graph 处于代表中段的状态，再测
  for _ in range(10): g.replay()
  torch.cuda.synchronize();t0=time.perf_counter()
  for _ in range(50):g.replay()
  torch.cuda.synchronize();ms=(time.perf_counter()-t0)*1000/50
 res['graph'].append(dict(Nmax=Nmax,Mx=Mx,ms=round(ms,4),last_step_dropped_mean=round(float(dec.last_dropped.float().mean()),1),last_step_dropped_max=int(dec.last_dropped.max())))
 del g,dec;gc.collect();torch.cuda.empty_cache()

# KeyBridge reference overhead, zero and open gates (prefill, inference; no claims of optimized speed).
kc_pc=PAATableConfig(d_model=128,n_heads=4,window=16,basis_slots=32,top_k=2,groups=2,
                     fallback_threshold=1e9,recon_weight=0.1,internal_norm=True,use_rel_pos=True)
kc_rc=RKM3Config(d_model=128,n_heads=4,modes=3,rank=16,value_rank=8,chunk=16,delta_path=False)
bc=KeyBridgeConfig(top_m=16,paa_chunk=32,prior_rank=16,gate_init=0.0)
b=PAAKeyBridge(kc_pc,kc_rc,bc).cuda().eval()
r=RKMv3(kc_rc).cuda().eval();r.load_state_dict(b.rkm.state_dict())
from greyparrot.paa_v11 import PAALookupFusionV11Sparse
p=PAALookupFusionV11Sparse(kc_pc,chunk=32,top_m=16).cuda().eval();p.load_state_dict(b.paa.state_dict())
x=torch.randn(1,512,128,device='cuda')
def basef():
 with torch.no_grad(): return r(x)+p(x)
ms_base=time_fn(basef,2,5)
def br0():
 with torch.no_grad(): return b(x)
ms_b0=time_fn(br0,2,5)
with torch.no_grad(): b.g_p2r.fill_(0.05);b.g_r2p.fill_(0.05)
ms_bopen=time_fn(br0,2,5)
res['keybridge_reference']={'T':512,'separate_modules_ms':round(ms_base,3),'bridge_gates_zero_ms':round(ms_b0,3),'bridge_gates_open_ms':round(ms_bopen,3),'note':'参考级稀疏读出与逐模块组合；不是优化后吞吐，不作为质量证据'}
print(json.dumps(res,ensure_ascii=False,indent=2))
