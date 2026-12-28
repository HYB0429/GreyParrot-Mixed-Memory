from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys,torch,math,time,json
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v12 import PAALookupFusionV12
from greyparrot.paa_v12_fused import prefill_exact_fused
from greyparrot.paa_subquadratic import prefill_landmark

torch.manual_seed(1);dev='cuda'
pc=PAATableConfig(d_model=768,n_heads=12,window=64,basis_slots=64,top_k=2,groups=4,fallback_threshold=1e9,recon_weight=1.0,internal_norm=True,use_rel_pos=True)
m=PAALookupFusionV12(pc).cuda().eval()

# alpha=1 必须精确退化为 PAA。
for T in [17,65,257,1024]:
 x=torch.randn(1,T,768,device=dev)
 with torch.no_grad():a=prefill_exact_fused(m,x);b=prefill_landmark(m,x,alpha=1.0)
 d=float((a-b).abs().max());print('alpha1 exact T',T,'maxdiff',d,flush=True);assert d<3e-5,d

# alpha 近似输出误差与有效时间指数。
Ts=[2048,4096,8192,16384,32768]
alphas=[0.25,0.5,0.75]
res={'exact':[],'landmark':[],'approx_quality':[]}
for T in Ts:
 x=torch.randn(1,T,768,device=dev)
 def bench(fn):
  with torch.no_grad():
   for _ in range(2):fn()
  torch.cuda.synchronize();t0=time.perf_counter()
  with torch.no_grad():
   for _ in range(5):fn()
  torch.cuda.synchronize();return (time.perf_counter()-t0)*1000/5
 ms=bench(lambda:prefill_exact_fused(m,x));res['exact'].append({'T':T,'ms':round(ms,3)})
 with torch.no_grad():r=m(x)
 for al in alphas:
  ms=bench(lambda:prefill_landmark(m,x,alpha=al,query_chunk=256))
  with torch.no_grad():y=prefill_landmark(m,x,alpha=al,query_chunk=256)
  rel=float((y-r).norm()/r.norm())
  res['landmark'].append({'T':T,'alpha':al,'m_target':1+al,'ms':round(ms,3),'rel_l2_to_exact':round(rel,5)})
  print('landmark',res['landmark'][-1],flush=True)
 print('exact',res['exact'][-1],flush=True)
 del x;torch.cuda.empty_cache()
# 拟合 m_eff：log t 对 log T 的斜率（只作为实测墙钟斜率）。
import numpy as np
fit={}
for al in alphas:
 ts=np.array([r['ms'] for r in res['landmark'] if r['alpha']==al]);tt=np.array(Ts)
 fit[str(1+al)]=float(np.polyfit(np.log(tt),np.log(ts),1)[0])
fit['exact']=float(np.polyfit(np.log(np.array(Ts)),np.log(np.array([r['ms'] for r in res['exact']])),1)[0])
res['fit_slope']=fit
print('FIT',fit,flush=True)
json.dump(res,open('/tmp/subquadratic_bench.json','w'),indent=2)
