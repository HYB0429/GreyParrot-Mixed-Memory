import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys,time,json,types,gc
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from greyparrot.paa import PAATableConfig
from greyparrot.paa_w import PAAW,state_tensor_bytes
from greyparrot.paa_w_backward import PAAWTrainFused,prefill_paa_w_fused_train
from greyparrot.paa_rkm_graph import PAAWGraph,RKM3Graph
from greyparrot.rkm3 import RKMv3,RKM3Config
from train_paa_rkm_compare import SmallLM

RESULT={}
def clone_state(st):return SimpleNamespace(**{k:(v.clone() if torch.is_tensor(v) else v) for k,v in vars(st).items()})
def timing(fn,warm=3,iters=10):
 for _ in range(warm):fn()
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
 for _ in range(iters):fn()
 torch.cuda.synchronize();dt=(time.perf_counter()-t)/iters
 return {'ms':round(dt*1000,3),'peak_mib':round(torch.cuda.max_memory_allocated()/2**20,1)}

def paa_training():
 torch.manual_seed(71);out=[]
 for T in [256,1024,4096]:
  cfg=PAATableConfig(d_model=128,n_heads=4,window=64,basis_slots=32,top_k=2,groups=2,fallback_threshold=1e9,recon_weight=.05)
  a=PAAW(cfg,code_window=512,chunk=256).cuda().train();b=PAAWTrainFused(cfg,code_window=512,chunk=256).cuda().train();b.load_state_dict(a.state_dict())
  x=torch.randn(1,T,128,device='cuda');target=torch.randn_like(x)
  def run(m,fused):
   m.zero_grad(set_to_none=True)
   y=prefill_paa_w_fused_train(m,x) if fused else m(x)
   loss=(y*target).mean()+.01*m.last_aux_loss;loss.backward()
  ra=timing(lambda:run(a,False),warm=2,iters=8);rb=timing(lambda:run(b,True),warm=2,iters=8)
  item={'T':T,'reference':ra,'fused':rb,'speedup':round(ra['ms']/rb['ms'],3)};out.append(item);print('PAAW_TRAIN',item,flush=True)
  del a,b,x,target;gc.collect();torch.cuda.empty_cache()
 RESULT['paa_w_module_train']=out

def fused_block_forward(self,h):
 y=self.paa.forward_fused_train(self.norm_p(h),BM=32,BK=32)+self.rkm(self.norm_r(h))
 aux=self.paa.last_aux_loss
 if self.rkm.last_aux_loss is not None:aux=aux+self.rkm.last_aux_loss
 return h+y,aux

def full_training():
 torch.manual_seed(72);a=SmallLM('paa_w_rkm',W=32,C=64).cuda().train();b=SmallLM('paa_w_rkm',W=32,C=64).cuda().train()
 for blk in b.blocks:
  old=blk.paa;new=PAAWTrainFused(old.cfg,code_window=old.C,chunk=old.chunk).cuda();new.load_state_dict(old.state_dict());blk.paa=new
  blk.forward=types.MethodType(fused_block_forward,blk)
 b.load_state_dict(a.state_dict());x=torch.randint(0,102400,(4,256),device='cuda');y=torch.randint(0,102400,(4,256),device='cuda')
 def run(m):
  m.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   logits=m(x);ce=F.cross_entropy(logits.float().reshape(-1,m.vocab),y.reshape(-1));loss=ce+.01*m.last_aux_loss
  loss.backward()
 ra=timing(lambda:run(a),warm=2,iters=10);rb=timing(lambda:run(b),warm=2,iters=10)
 RESULT['small_lm_train']={'reference':ra,'fused':rb,'speedup':round(ra['ms']/rb['ms'],3)};print('SMALL_LM_TRAIN',RESULT['small_lm_train'],flush=True)
 del a,b,x,y;gc.collect();torch.cuda.empty_cache()

def rkm_scan():
 torch.manual_seed(73);out=[]
 base=dict(d_model=128,n_heads=4,modes=4,rank=16,value_rank=8,chunk=32,delta=True,decay_lo=.5,decay_hi=.99)
 models={}
 for name,dp,solver in [('exact',True,'exact'),('neumann2',True,'neumann2'),('additive',False,'exact')]:
  m=RKMv3(RKM3Config(**base,delta_path=dp,delta_solver=solver)).cuda().train()
  with torch.no_grad():m.delta_gate.fill_(.1)
  m.refresh_delta_active();models[name]=m
 models['neumann2'].load_state_dict(models['exact'].state_dict());models['additive'].load_state_dict(models['exact'].state_dict())
 x=torch.randn(2,1024,128,device='cuda')
 for name,m in models.items():
  def run():
   m.zero_grad(set_to_none=True);m(x).square().mean().backward()
  r=timing(run,warm=2,iters=10);out.append({'variant':name,**r});print('RKM_SCAN',out[-1],flush=True)
 RESULT['rkm_scan_1024']=out
 del models,x;gc.collect();torch.cuda.empty_cache()

def decode():
 torch.manual_seed(74);out=[]
 pc=PAATableConfig(d_model=768,n_heads=12,window=64,basis_slots=64,top_k=2,groups=4,fallback_threshold=1e9)
 for B in [1,4]:
  m=PAAW(pc,code_window=512,chunk=256).cuda().eval();x=torch.randn(B,712,768,device='cuda')
  with torch.no_grad():
   _,st=m(x[:,:512],return_state=True);g=PAAWGraph(m,st,x[:,512:513])
   def eager():
    s=clone_state(st)
    for t in range(512,712):m.step(x[:,t:t+1],s)
   def graphed():
    g.load_prefill_state(st)
    for t in range(512,712):g.step(x[:,t:t+1])
  re=timing(eager,warm=1,iters=3);rg=timing(graphed,warm=1,iters=5)
  item={'B':B,'eager_ms_per_token':re['ms']/200,'graph_ms_per_token':rg['ms']/200,'speedup':re['ms']/rg['ms'],'state_mib':state_tensor_bytes(st)/2**20}
  out.append(item);print('PAAW_DECODE',item,flush=True)
  del m,x,g,st;gc.collect();torch.cuda.empty_cache()
 RESULT['paa_w_decode']=out
 out=[];cfg=RKM3Config(d_model=512,n_heads=8,modes=4,rank=16,value_rank=8,chunk=32,delta=True,delta_path=True,delta_solver='exact')
 for B in [1,4]:
  m=RKMv3(cfg).cuda().eval()
  with torch.no_grad():m.delta_gate.fill_(.1)
  m.refresh_delta_active();x=torch.randn(B,264,512,device='cuda')
  with torch.no_grad():_,st=m(x[:,:64],return_state=True);g=RKM3Graph(m,st,64,x[:,64:65])
  def eager():
   s=st.clone()
   for t in range(64,264):_,s=m.step(x[:,t:t+1],s,position=t)
  def graphed():
   g.load_prefill_state(st,64)
   for t in range(64,264):g.step(x[:,t:t+1])
  re=timing(eager,warm=1,iters=3);rg=timing(graphed,warm=1,iters=5)
  item={'B':B,'eager_ms_per_token':re['ms']/200,'graph_ms_per_token':rg['ms']/200,'speedup':re['ms']/rg['ms'],'state_mib':st.numel()*st.element_size()/2**20}
  out.append(item);print('RKM_DECODE',item,flush=True)
  del m,x,g,st;gc.collect();torch.cuda.empty_cache()
 RESULT['rkm_decode']=out

if __name__=='__main__':
 paa_training();full_training();rkm_scan();decode()
 with open('/root/autodl-tmp/paa_rkm_full_enhance/benchmarks.json','w') as f:json.dump(RESULT,f,indent=2)
 print('BENCH_FULL_ENHANCE_OK',flush=True)
