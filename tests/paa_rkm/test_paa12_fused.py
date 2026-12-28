from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys, torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v12 import PAALookupFusionV12,PAA12CandidateGraph
from greyparrot.paa_v12_fused import prefill_exact_fused,PAA12FusedCandidateGraph

torch.manual_seed(0);dev='cuda'
def md(a,b):return float((a-b).abs().max())
for dh,H in [(64,4),(24,2)]:
 cfg=PAATableConfig(d_model=dh*H,n_heads=H,window=16,basis_slots=32,top_k=2,groups=2,fallback_threshold=1e9,recon_weight=0.2,internal_norm=True,use_rel_pos=True)
 m=PAALookupFusionV12(cfg).cuda().eval()
 with torch.no_grad():m.rel_bias.copy_(torch.linspace(-0.3,0.2,cfg.window))
 for T in [1,7,16,17,63,100]:
  x=torch.randn(2,T,dh*H,device=dev)
  with torch.no_grad(): ref=m(x);yf=prefill_exact_fused(m,x,BM=16,BK=32)
  d=md(ref,yf);print('prefill fp32',dh,T,'maxdiff',d,flush=True);assert d<3e-4,(dh,T,d)
  # return state 与 fused 后续精确 step 一致性
  with torch.no_grad():
   yo,st=prefill_exact_fused(m,x[:,:max(1,T//2)],return_state=True,position_offset=9,BM=16,BK=32)
   ys=[yo]
   for t in range(max(1,T//2),T):
    o,st=m.step(x[:,t:t+1],st);ys.append(o)
   full=m(x)
  d=md(torch.cat(ys,1),full);print('fused state parity',dh,T,d,flush=True);assert d<5e-4
# bf16 autocast
cfg=PAATableConfig(d_model=256,n_heads=4,window=32,basis_slots=32,top_k=2,groups=2,fallback_threshold=1e9)
m=PAALookupFusionV12(cfg).cuda().eval();x=torch.randn(1,130,256,device=dev)
with torch.autocast('cuda',dtype=torch.bfloat16):r=m(x)
with torch.autocast('cuda',dtype=torch.bfloat16):f=prefill_exact_fused(m,x,BM=32,BK=64)
rel=(f.float()-r.float()).norm()/r.float().norm()
print('prefill bf16 rel_l2',float(rel),'maxdiff',md(r.float(),f.float()),flush=True);assert rel<0.03

# decode fused vs baseline candidate graph
cfg=PAATableConfig(d_model=128,n_heads=4,window=16,basis_slots=32,top_k=2,groups=2,fallback_threshold=1e9,internal_norm=True)
m=PAALookupFusionV12(cfg).cuda().eval();x0=torch.randn(1,120,128,device=dev);x=torch.randn(1,40,128,device=dev)
for Mx in [16,64,256]:
 b=PAA12CandidateGraph(m,1,Nmax=512,Mx=Mx,top_m=8,allow_exact_off=True)
 f=PAA12FusedCandidateGraph(m,1,Nmax=512,Mx=Mx,top_m=8,allow_exact_off=True)
 with torch.no_grad():_,st=m.prefill(x0)
 b.load_prefill_state(st);f.load_prefill_state(st);yb=[];yf=[]
 with torch.no_grad():
  for t in range(40):yb.append(b.step(x[:,t:t+1]));yf.append(f.step(x[:,t:t+1]))
 d=md(torch.cat(yb,1),torch.cat(yf,1));print('decode Mx',Mx,'maxdiff',d,'dropped last',int(f.last_dropped.max()),flush=True);assert d<2e-4,(Mx,d)
print('ALL FUSED TESTS PASSED')
