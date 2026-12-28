import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse,json,math,os,time,copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import sys
from greyparrot.paa import PAATableConfig
from greyparrot.rkm3 import RKM3Config
from greyparrot.keybridge import PAAKeyBridge,KeyBridgeConfig

class RMSNorm(nn.Module):
    def __init__(self,d,eps=1e-6):super().__init__();self.w=nn.Parameter(torch.ones(d));self.eps=eps
    def forward(self,x):
        dt=x.dtype;return ((x.float()*torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+self.eps)).to(dt))*self.w

class Block(nn.Module):
    def __init__(self,pc,rc,bc):
        super().__init__();self.norm=RMSNorm(pc.d_model);self.mix=PAAKeyBridge(pc,rc,bc)
    def forward(self,h):
        y,aux=self.mix(self.norm(h)),self.mix.last_aux_loss
        return h+y,aux

class SmallLM(nn.Module):
    def __init__(self,vocab=102400,d=128,n_layer=4,top_m=8):
        super().__init__()
        pc=PAATableConfig(d_model=d,n_heads=4,window=32,basis_slots=32,top_k=2,groups=2,
                          fallback_threshold=1e9,recon_weight=0.05,internal_norm=True,use_rel_pos=True)
        rc=RKM3Config(d_model=d,n_heads=4,modes=4,rank=16,value_rank=8,chunk=32,delta=True,delta_path=False,
                      decay_lo=0.5,decay_hi=0.99,use_qk_temp=True)
        bc=KeyBridgeConfig(top_m=top_m,paa_chunk=32,prior_rank=16,gate_init=0.0)
        self.emb=nn.Embedding(vocab,d);nn.init.normal_(self.emb.weight,mean=0.0,std=0.02)
        self.blocks=nn.ModuleList([Block(pc,rc,bc) for _ in range(n_layer)])
        self.norm=RMSNorm(d);self.d=d;self.vocab=vocab
    def forward(self,ids):
        h=self.emb(ids);aux=0
        for b in self.blocks:
            h,a=b(h);aux=aux+a
        h=self.norm(h)
        logits=F.linear(h,self.emb.weight)  # tied embedding
        self.last_aux_loss=aux/len(self.blocks)
        return logits

VARIANTS={
 'frozen_zero':(False,False),
 'paa_to_rkm':(True,False),
 'rkm_to_paa':(False,True),
 'both_open':(True,True),
}

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2026);p.add_argument('--steps',type=int,default=1000);p.add_argument('--batch',type=int,default=8)
 p.add_argument('--seq',type=int,default=128);p.add_argument('--variants',default=','.join(VARIANTS));p.add_argument('--out',default='/root/autodl-tmp/keybridge_real_lm');p.add_argument('--smoke',action='store_true')
 a=p.parse_args();os.makedirs(a.out,exist_ok=True)
 torch.set_float32_matmul_precision('high')
 vocab=102400;L=a.seq
 train=np.load('/root/autodl-tmp/gp1b/train_0.npy',mmap_mode='r');val=np.load('/root/autodl-tmp/gp1b/val_0.npy',mmap_mode='r')
 print('data',train.shape,train.dtype,'max sample',int(train[:100000].max()),'val',val.shape,flush=True)
 # 固定验证集；四组完全共用。
 VN=256;g=np.random.default_rng(999);pos=g.integers(0,len(val)-L-1,size=VN)
 vx=np.stack([np.asarray(val[i:i+L],dtype=np.int64) for i in pos]);vy=np.stack([np.asarray(val[i+1:i+L+1],dtype=np.int64) for i in pos])
 vx=torch.from_numpy(vx).cuda();vy=torch.from_numpy(vy).cuda()
 summary=[]
 for name in a.variants.split(','):
  torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
  model=SmallLM(vocab=vocab).cuda()
  gp,gr=VARIANTS[name];model.blocks[0] if False else None
  for b in model.blocks:
   b.mix.g_p2r.requires_grad_(gp);b.mix.g_r2p.requires_grad_(gr)
  nparam=sum(x.numel() for x in model.parameters());ntrain=sum(x.numel() for x in model.parameters() if x.requires_grad)
  lr=5e-4
  opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(0.9,0.95),weight_decay=0.05)
  # 所有变体使用完全相同的随机批次起点序列。
  rg=np.random.default_rng(20261228 + (a.seed-2026));starts=rg.integers(0,len(train)-L-1,size=a.steps*a.batch)
  def run_val():
   model.eval();losses=[]
   with torch.no_grad():
    for i in range(0,VN,16):
     with torch.autocast('cuda',dtype=torch.bfloat16):
      logits=model(vx[i:i+16]);loss=F.cross_entropy(logits.float().reshape(-1,vocab),vy[i:i+16].reshape(-1))
     losses.append(float(loss)*len(vy[i:i+16]))
   model.train();return sum(losses)/VN
  t0=time.time();model.train();best=1e9;best_state=None;trace=[];nan_skip=0
  ve0=run_val();best=ve0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  for step in range(1,a.steps+1):
   ids=starts[(step-1)*a.batch:step*a.batch]
   xb=np.stack([np.asarray(train[i:i+L],dtype=np.int64) for i in ids]);yb=np.stack([np.asarray(train[i+1:i+L+1],dtype=np.int64) for i in ids])
   xb=torch.from_numpy(xb).cuda(non_blocking=True);yb=torch.from_numpy(yb).cuda(non_blocking=True)
   # cosine schedule, 5% warmup
   warm=max(10,a.steps//20);lr_mult=(step/warm) if step<warm else (0.1+0.9*0.5*(1+math.cos(math.pi*(step-warm)/max(1,a.steps-warm))))
   for pg in opt.param_groups:pg['lr']=lr*lr_mult
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=model(xb);ce=F.cross_entropy(logits.float().reshape(-1,vocab),yb.reshape(-1));loss=ce+0.01*model.last_aux_loss
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
   if not torch.isfinite(loss):nan_skip+=1
   if step%max(1,a.steps//5)==0 or step==1:
    trace.append(dict(step=step,ce=round(float(ce),4),gn=round(float(gn),3)))
   if step%max(1,a.steps//2)==0 or step==a.steps:
    ve=run_val()
    if ve<best:
     best=ve;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    print(name,'step',step,'train_ce',round(float(ce),4),'val_ce',round(ve,4),'best',round(best,4),'sec',round(time.time()-t0,1),flush=True)
  ve=run_val()
  if ve<best:
   best=ve;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  gpm=float(np.mean([float(b.mix.g_p2r.detach().abs().mean()) for b in model.blocks]));grm=float(np.mean([float(b.mix.g_r2p.detach().abs().mean()) for b in model.blocks]))
  item=dict(seed=a.seed,variant=name,open_p2r=gp,open_r2p=gr,params=nparam,trainable_params=ntrain,steps=a.steps,batch=a.batch,seq=a.seq,tokens_seen=a.steps*a.batch*L,
            val_ce_start=round(ve0,5),val_ce_final=round(ve,5),val_ce_best=round(best,5),gate_p2r_abs_mean=round(gpm,6),gate_r2p_abs_mean=round(grm,6),
            nan_or_nonfinite=nan_skip,seconds=round(time.time()-t0,2),trace=trace)
  summary.append(item);json.dump(summary,open(os.path.join(a.out,'summary.json'),'w'),indent=2)
  # 保存最小可分析 checkpoint（含完整模型，后续可加 best 跟踪）
  torch.save(dict(model=model.state_dict(),item=item),os.path.join(a.out,name+'_final.pt'))
  torch.save(dict(model=best_state,item=item),os.path.join(a.out,name+'_best.pt'))
  print('RESULT',json.dumps(item,ensure_ascii=False),flush=True)
 print('SUMMARY',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
