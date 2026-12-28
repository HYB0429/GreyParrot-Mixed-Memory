import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys,os,json,time,math
import torch
import torch.nn.functional as F
from train_paa_rkm_compare import SmallLM,VARIANTS

VOCAB=64;L=256;W=32;C=64;DISTANCES=[24,48,80,96,128,192]
def make_batch(B,L,gen,dist=None):
 x=torch.randint(40,64,(B,L),device='cuda',generator=gen)
 key=torch.randint(8,24,(B,),device='cuda',generator=gen);val=torch.randint(24,40,(B,),device='cuda',generator=gen)
 if dist is None:dist=torch.randint(8,201,(B,),device='cuda',generator=gen)
 else:dist=torch.full((B,),int(dist),device='cuda',dtype=torch.long)
 p=(L-2)-dist
 x[torch.arange(B,device='cuda'),p]=2
 x[torch.arange(B,device='cuda'),p+1]=key
 x[torch.arange(B,device='cuda'),p+2]=val
 x[:,-2]=3;x[:,-1]=key
 return x,val

@torch.no_grad()
def eval_model(m,evals):
 m.eval();out={}
 for d,(x,y) in evals.items():
  pred=[]
  for i in range(0,len(x),64):
   with torch.autocast('cuda',dtype=torch.bfloat16):logits=m(x[i:i+64])
   pred.append(logits[:,-1].argmax(-1))
  pred=torch.cat(pred);out[str(d)]=round(float((pred==y).float().mean()),4)
 m.train();return out

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=600);ap.add_argument('--batch',type=int,default=16)
 ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--out',default='/root/autodl-tmp/paa_rkm_full_enhance/recall')
 a=ap.parse_args();os.makedirs(a.out,exist_ok=True);torch.set_float32_matmul_precision('high')
 geval={d:torch.Generator(device='cuda').manual_seed(9000+d) for d in DISTANCES}
 evals={d:make_batch(512,L,geval[d],d) for d in DISTANCES}
 torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 common=SmallLM('paa_full_rkm',vocab=VOCAB,d=128,n_layer=2,W=W,C=C).state_dict();summary=[]
 for name in VARIANTS:
  torch.manual_seed(a.seed+991);torch.cuda.manual_seed_all(a.seed+991)
  m=SmallLM(name,vocab=VOCAB,d=128,n_layer=2,W=W,C=C).cuda();m.load_state_dict(common,strict=False)
  opt=torch.optim.AdamW(m.parameters(),lr=1e-3,betas=(.9,.95),weight_decay=.01)
  gen=torch.Generator(device='cuda').manual_seed(12345+a.seed);best=-1;best_state=None;t0=time.time();trace=[]
  for step in range(1,a.steps+1):
   x,y=make_batch(a.batch,L,gen);warm=20
   lm=step/warm if step<warm else .1+.9*.5*(1+math.cos(math.pi*(step-warm)/(a.steps-warm)))
   for pg in opt.param_groups:pg['lr']=1e-3*lm
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=m(x);ce=F.cross_entropy(logits[:,-1].float(),y);loss=ce+.01*m.last_aux_loss
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   if step%100==0 or step==1:
    trace.append({'step':step,'ce':round(float(ce),4),'gn':round(float(gn),3),'sec':round(time.time()-t0,1)});print(name,trace[-1],flush=True)
   if step%300==0 or step==a.steps:
    acc=eval_model(m,evals);score=sum(acc.values())/len(acc)
    if score>best:best=score;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    print(name,'step',step,'acc',acc,flush=True)
  acc=eval_model(m,evals);score=sum(acc.values())/len(acc)
  if score>best:best=score;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
  item={'variant':name,'seed':a.seed,'steps':a.steps,'batch':a.batch,'examples':a.steps*a.batch,
        'final_accuracy':acc,'mean_accuracy':round(score,4),'best_mean_accuracy':round(best,4),
        'seconds':round(time.time()-t0,2),'trace':trace}
  summary.append(item);json.dump(summary,open(os.path.join(a.out,'summary.json'),'w'),indent=2)
  torch.save({'model':m.state_dict(),'item':item},os.path.join(a.out,name+'_final.pt'))
  torch.save({'model':best_state,'item':item},os.path.join(a.out,name+'_best.pt'))
  print('RECALL_RESULT',json.dumps(item),flush=True)
  del m,opt,best_state;torch.cuda.empty_cache()
 print('RECALL_SUMMARY',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
