from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys,torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_v11 import PAALookupFusionV11
from greyparrot.paa_w import PAAW,state_tensor_bytes

torch.manual_seed(3);dev='cuda'
for W,C in [(8,16),(16,64)]:
 for th in [1e9,0.02]:
  cfg=PAATableConfig(d_model=96,n_heads=4,window=W,basis_slots=32,top_k=2,groups=2,fallback_threshold=th,recon_weight=0.2,internal_norm=True,use_rel_pos=True)
  m=PAAW(cfg,code_window=C,chunk=32).cuda().eval()
  with torch.no_grad():
   x=torch.randn(2,157,cfg.d_model,device=dev)
   yfull=m(x)
   for cut,off in [(0,0),(3,11),(W+2,29),(50,73),(150,5)]:
    if cut==0: y,st=m(x[:,:1],position_offset=off) if False else (None,None)
   # 多种前缀、非零 position_offset 与长序列连续 step
   for cut,off in [(1,0),(7,13),(W+2,29),(50,73),(150,5)]:
    y0,st=m.prefill if False else m(x[:,:cut],return_state=True,position_offset=off)
    outs=[y0]
    for t in range(cut,157):
     o,st=m.step(x[:,t:t+1],st);outs.append(o)
    y=torch.cat(outs,1)
    # 参照带相同 position_offset 的完整前向（相对位置本身不依赖绝对 offset）
    yr=m(x,position_offset=off)
    d=float((y-yr).abs().max())
    assert d<3e-4,(W,C,th,cut,off,d)
   print('state parity OK',W,C,th,flush=True)

# C 覆盖全部历史 -> 与 PAA 1.1 精确分支一致
for th in [1e9,0.02]:
 cfg=PAATableConfig(d_model=128,n_heads=4,window=16,basis_slots=32,top_k=2,groups=2,fallback_threshold=th,internal_norm=True)
 mw=PAAW(cfg,code_window=1000,chunk=64).cuda().eval();ref=PAALookupFusionV11(cfg,chunk=512).cuda().eval();ref.load_state_dict(mw.state_dict())
 for T in [15,16,17,100,300]:
  x=torch.randn(1,T,128,device=dev)
  with torch.no_grad():a=mw(x);b=ref(x)
  d=float((a-b).abs().max());print('C=T equivalent',th,T,d,flush=True);assert d<1e-4,(th,T,d)

# 固定内存：长 decode 后 state tensor 字节不增长
cfg=PAATableConfig(d_model=96,n_heads=4,window=16,basis_slots=32,top_k=2,groups=2,fallback_threshold=0.02)
m=PAAW(cfg,code_window=64).cuda().eval();x=torch.randn(1,150,96,device=dev)
with torch.no_grad():
 _,st=m(x,return_state=True);b0=state_tensor_bytes(st)
 for t in range(150,1500):
  _,st=m.step(x[:,t%150:t%150+1],st,);st.next_position=torch.tensor(t+1,device=dev)
 b1=state_tensor_bytes(st)
print('state bytes',b0,b1,'positions next',int(st.next_position));assert b0==b1
print('ALL PAA-W TESTS PASSED')
