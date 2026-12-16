"""Exploratory follow-up: training duration versus directed anchor allocation."""
import csv
import numpy as np
from core import *
from run import *
D=Design(3); rows=[]; truth=genmodel(D,3,'correlated')
for seed in (17,31,47,59):
 x,u,y=sample(np.random.default_rng(seed),D,truth,420,8,.28)
 _,U,Y=sample(np.random.default_rng(391700+seed),D,truth,240,12,.28)
 n=168; rng=np.random.default_rng(seed+239);p=rng.permutation(x.size); base=p[:n]
 order=np.random.default_rng(seed+239).permutation(len(x))
 clustered=(order[:21,None]*x.shape[1]+np.arange(x.shape[1])).ravel()
 # Directed sampling only uses original observable masks/values, not hidden truth.
 visible_disagreement=np.sum(y[:,:,1:]>=0,axis=-1)+(y[:,:,0]>=0)
 visible_disagreement=visible_disagreement+2*((y[:,:,0]>=0)&(y[:,:,1]>=0)&(y[:,:,0]!=y[:,:,1]))
 v=-visible_disagreement.ravel()[p]; directed=p[np.argsort(v,kind='stable')[:n]]
 for name,ids,steps in [('random',base,22),('random',base,100),('clustered',clustered,22),('disagreement',directed,22),('noisy',base,22)]:
  a=np.full_like(x,-1);a.flat[ids]=x.flat[ids]
  if name=='noisy':
   on=ids[:round(len(ids)*.15)];a.flat[on]=(a.flat[on]+1)%3
  m,ll=fit(D,u,y,a,3,(0,1),'joint',seed+77,steps=steps,restarts=2)
  rows.append(dict(seed=seed,scheme=name,n_anchors=len(ids),steps=steps,
     count0=int((a==0).sum()),count1=int((a==1).sum()),count2=int((a==2).sum()),train_evidence=ll,
     joint_KL_per_node=joint_kl(truth,D,U,Y,m)))
with open('results/anchors.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
