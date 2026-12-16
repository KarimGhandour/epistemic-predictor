import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
def read(name):return list(csv.DictReader(open(Path('results')/name)))
def means(rows,keys,vals):
 d=defaultdict(list)
 for row in rows:d[tuple(row[k] for k in keys)].append(row)
 out={}
 for k,L in d.items():
  rr={}
  for v in vals:
   x=np.array([float(l[v]) for l in L]); x=x[np.isfinite(x)]
   if not len(x):continue
   n=len(x);m=x.mean();u=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>1 else 0
   rr[v]=dict(mean=float(m),ci95=[float(m-u),float(m+u)],n=n)
  out[' / '.join(k)]=rr
 return out
rows=read('core-eval.csv')
out={'core':means(rows,('frac','test','family'),('marg_kl','joint_kl_per_node','event_tail_log_error','nll_per_time')),
     'direct':means(read('direct-neural.csv'),('frac','test'),('marginal_KL','brier')),
     'anchors':means(read('anchors.csv'),('scheme','steps'),('joint_KL_per_node',)),
     'copies':means(read('copy-stress.csv'),('regime','model'),('posterior_kl','excess_brier','false_positive_mass','true_positive_mass'))}
D={}
for r in rows:D[r['frac'],r['test'],r['seed'],r['family']]=float(r['joint_kl_per_node'])
paired=[]
for (f,k,s,m),v in D.items():
 if m=='joint':paired.append(dict(frac=f,test=k,seed=s,joint_minus_independent=v-D[f,k,s,'independent']))
out['paired_joint_minus_independent']=means(paired,('frac','test'),('joint_minus_independent',))
print(json.dumps(out,indent=2))
