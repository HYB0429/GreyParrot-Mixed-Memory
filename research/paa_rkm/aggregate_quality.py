import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json,os,statistics
root='/root/autodl-tmp/paa_rkm_full_enhance'
rows=[]
for seed in [2026,2027]:
 p=os.path.join(root,f'summary_seed{seed}.json')
 if os.path.exists(p):rows.extend(json.load(open(p)))
out={}
for name in sorted(set(r['variant'] for r in rows)):
 rs=[r for r in rows if r['variant']==name]
 def stat(key):
  a=[float(r[key]) for r in rs]
  return {'values':a,'mean':statistics.mean(a),'sample_std':statistics.stdev(a) if len(a)>1 else 0.0}
 out[name]={'seeds':[r['seed'] for r in rs],'val_ce_final':stat('val_ce_final'),
            'tokens_per_sec':stat('train_tokens_per_sec'),'peak_memory_mib':stat('peak_memory_mib'),
            'context_ce':{T:{'values':[r['context_ce'][T] for r in rs],
                             'mean':statistics.mean([r['context_ce'][T] for r in rs])} for T in ['512','1024']}}
p=os.path.join(root,'recall','summary.json')
if os.path.exists(p):out['recall']=json.load(open(p))
json.dump(out,open(os.path.join(root,'aggregate_quality.json'),'w'),indent=2)
print(json.dumps(out,indent=2))
