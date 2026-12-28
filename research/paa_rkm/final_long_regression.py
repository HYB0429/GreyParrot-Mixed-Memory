import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys,time,json,gc
import torch
from types import SimpleNamespace
from greyparrot.paa import PAATableConfig
from greyparrot.paa_w import PAAW,state_tensor_bytes
from greyparrot.paa_w_fused import prefill_paa_w_stream
from greyparrot.paa_rkm_graph import PAAWGraph,RKM3Graph
from greyparrot.rkm3 import RKMv3,RKM3Config

def clone_state(st):return SimpleNamespace(**{k:(v.clone() if torch.is_tensor(v) else v) for k,v in vars(st).items()})
def main():
 torch.manual_seed(20261229);res={}
 pc=PAATableConfig(d_model=768,n_heads=12,window=64,basis_slots=64,top_k=2,groups=4,fallback_threshold=1e9)
 m=PAAW(pc,code_window=512,chunk=256).cuda().eval()
 # 同段形状预热，1M 数字不计 Triton JIT。
 x=torch.randn(1,131072,768,device='cuda')
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):y=prefill_paa_w_stream(m,x,segment_len=16384,return_state=True)
 del x,y;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
 T=1048576;x=torch.randn(1,T,768,device='cuda');torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):y,st=prefill_paa_w_stream(m,x,segment_len=16384,return_state=True)
 torch.cuda.synchronize();sec=time.perf_counter()-t0
 res['paa_w_1m_prefill']={'seconds':sec,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'state_mib':state_tensor_bytes(st)/2**20,'next_position':int(st.next_position)}
 print('LONG_1M_PREFILL',res['paa_w_1m_prefill'],flush=True)
 del x,y;gc.collect();torch.cuda.empty_cache()
 xin=torch.randn(1,1,768,device='cuda')
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  se=clone_state(st);ye,se=m.step(xin,se);g=PAAWGraph(m,st,xin);yg=g.step(xin).clone()
  res['paa_w_1m_graph']={'output_maxdiff':(ye-yg).abs().max().item(),'state_mib':state_tensor_bytes(g.state)/2**20}
  for k,v in vars(se).items():
   if torch.is_tensor(v):
    a=getattr(g.state,k)
    assert ((a==v).all() if v.dtype in (torch.bool,torch.long,torch.int16) else (a-v).abs().max()<1e-4),k
  def eager():
   g.load_prefill_state(st)
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for _ in range(50):m.step(xin,g.state)
  def graphed():
   g.load_prefill_state(st)
   for _ in range(100):g.step(xin)
  eager();graphed();torch.cuda.synchronize();t0=time.perf_counter();eager();torch.cuda.synchronize();es=(time.perf_counter()-t0)/50
  torch.cuda.synchronize();t0=time.perf_counter();graphed();torch.cuda.synchronize();gs=(time.perf_counter()-t0)/100
 res['paa_w_1m_graph'].update({'eager_ms_per_token':es*1000,'graph_ms_per_token':gs*1000,'speedup':es/gs})
 print('LONG_1M_GRAPH',res['paa_w_1m_graph'],flush=True)
 del m,g,st,se,xin;gc.collect();torch.cuda.empty_cache()
 # RKM 在非零长位置上的动态 RoPE/phase 与 eager 一致。
 cfg=RKM3Config(d_model=512,n_heads=8,modes=4,rank=16,value_rank=8,chunk=32,delta=True,delta_path=True,delta_solver='exact')
 r=RKMv3(cfg).cuda().eval();x=torch.randn(1,33,512,device='cuda')
 with torch.no_grad():
  _,rs=r(x[:,:32],return_state=True);re,sre=r.step(x[:,32:33],rs,position=T);rg=RKM3Graph(r,rs,T,x[:,32:33]);rr=rg.step(x[:,32:33])
 res['rkm_1m_position_graph']={'output_maxdiff':(re-rr).abs().max().item(),'state_maxdiff':(sre-rg.state).abs().max().item(),'next_position':int(rg.next_position)}
 print('RKM_LONG_POSITION',res['rkm_1m_position_graph'],flush=True)
 with open('/root/autodl-tmp/paa_rkm_full_enhance/long_regression.json','w') as f:json.dump(res,f,indent=2)
 print('FINAL_LONG_REGRESSION_OK',flush=True)
if __name__=='__main__':main()
