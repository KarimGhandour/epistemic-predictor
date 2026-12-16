import json
from itertools import product
import numpy as np
from core import *
from run import genmodel,sample,joint_kl
O={}
rng=np.random.default_rng(6029)
for K in (2,3,4):
 D=Design(3);m=genmodel(D,K,'correlated')
 _,u,y=sample(rng,D,m,8,5,.4); p,j,z=query(m,D,u,y,K-1,3)
 states=np.array(list(product(range(K),repeat=5)))
 err=0
 for b in range(len(u)):
  w=m.pi[states[:,0]].copy()
  for t in range(5):
   if t: w*=m.A[u[b,t],states[:,t-1],states[:,t]]
   okay=np.all((y[b,t]<0)|(D.patterns==y[b,t]),axis=-1)
   w*=m.E[states[:,t]][:,okay].sum(1)
  assert abs(w.sum()-np.exp(z[b]))<1e-12
  w/=w.sum();q=np.array([np.bincount(states[:,t],w,minlength=K) for t in range(5)])
  err=max(err,np.max(abs(p[b]-q)),abs(j[b]-w[np.all(states[:,-3:]==K-1,axis=1)].sum()))
 assert err<1e-12
 assert abs(joint_kl(m,D,u,y,m))<1e-12
 # Non-identical counterpart independently enumerated for whole-path KL.
 n=genmodel(D,K,'independent')
 d=[]
 for b in range(len(u)):
  ws=[]
  for a in (m,n):
   w=a.pi[states[:,0]].copy()
   for t in range(5):
    if t:w*=a.A[u[b,t],states[:,t-1],states[:,t]]
    okay=np.all((y[b,t]<0)|(D.patterns==y[b,t]),axis=-1)
    w*=a.E[states[:,t]][:,okay].sum(1)
   ws.append(w/w.sum())
  d.append(np.sum(ws[0]*np.log(ws[0]/ws[1]))/5)
 assert abs(np.mean(d)-joint_kl(m,D,u,y,n))<1e-12
 O[str(K)]={'enumerated_paths_per_case':len(states),'cases':len(u),'max_abs_error':err}
assert np.array_equal(dedup([(0,0,'a',1),(0,0,'a',1)],2,3),dedup([(0,0,'a',1)],2,3))
try:dedup([(0,0,'a',1),(0,0,'a',0)],2,3)
except ValueError:pass
else:raise AssertionError('conflicting lineage accepted')
m.support[1]=False
try:future(m,m.pi,[1])
except ValueError:pass
else:raise AssertionError('unsupported intervention accepted')
print(json.dumps(O,indent=2))
