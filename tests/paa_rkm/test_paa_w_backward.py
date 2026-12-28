from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
import sys,torch
from greyparrot.paa import PAATableConfig
from greyparrot.paa_w import PAAW
from greyparrot.paa_w_backward import PAAWTrainFused,prefill_paa_w_fused_train

torch.manual_seed(7);dev='cuda'
for dh,H in [(64,4),(24,2)]:
 for th in [1e9,0.02]:
  cfg=PAATableConfig(d_model=dh*H,n_heads=H,window=16,basis_slots=32,top_k=2,groups=2,
                     fallback_threshold=th,recon_weight=0.3,internal_norm=True,use_rel_pos=True)
  a=PAAW(cfg,code_window=32,chunk=32).to(dev);b=PAAWTrainFused(cfg,code_window=32,chunk=32).to(dev)
  b.load_state_dict(a.state_dict());a.train();b.train()
  with torch.no_grad():
   a.rel_bias.copy_(torch.randn_like(a.rel_bias)*0.1);b.load_state_dict(a.state_dict())
  for T in [17,65,137]:
   x=torch.randn(2,T,dh*H,device=dev,requires_grad=True);x2=x.detach().clone().requires_grad_(True);target=torch.randn_like(x)
   a.zero_grad(set_to_none=True);b.zero_grad(set_to_none=True)
   ya=a(x);yb=prefill_paa_w_fused_train(b,x2,BM=16,BK=32)
   lossa=(ya*target).mean()+0.1*a.last_aux_loss;lossb=(yb*target).mean()+0.1*b.last_aux_loss
   lossa.backward();lossb.backward()
   dy=float((ya-yb).abs().max());rel_dy=float((ya-yb).norm()/ya.norm())
   rel_x=float((x.grad-x2.grad).norm()/(x.grad.norm()+1e-12))
   worst=0.0;worst_name=''
   for (n1,p1),(n2,p2) in zip(a.named_parameters(),b.named_parameters()):
    assert n1==n2
    if p1.grad is None or p2.grad is None:continue
    rel=float((p1.grad-p2.grad).norm()/(p1.grad.norm()+1e-12))
    if rel>worst:worst=rel;worst_name=n1
   print('case',dh,th,T,'output rel',rel_dy,'input grad rel',rel_x,'grad worst rel',worst,worst_name,flush=True)
   assert rel_dy<1e-5,(dh,th,T,rel_dy)
   assert rel_x<0.02,(dh,th,T,rel_x)
   assert worst<0.02,(dh,th,T,worst,worst_name)
print('ALL PAA-W CUSTOM BACKWARD GRADIENT TESTS PASSED')
