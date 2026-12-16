"""Small amortized neural state classifier on same verified labels and evidence."""
import csv
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from core import *
from run import genmodel,sample,marg_kl
D=Design(3);N=420;K=3; hidden=16;rows=[]
def features(u,y):
 a=np.concatenate([np.eye(3)[y+1].reshape(*u.shape,-1),np.eye(2)[u]],axis=-1)
 p=np.pad(a,((0,0),(1,1),(0,0)))
 return np.concatenate([p[:,:-2],a,p[:,2:]],axis=-1)
for seed in (17,31,47,59):
 tr=genmodel(D,3,'correlated');x,u,y=sample(np.random.default_rng(seed),D,tr,N,8,.28)
 F=features(u,y);rank=np.random.default_rng(seed+239).permutation(x.size)
 sz=F.shape[-1]; count=(sz+1)*hidden+(hidden+1)*K
 for frac in (.05,.25,1.):
  ids=rank[:round(frac*x.size)];X=F.reshape(-1,sz)[ids];Y=np.eye(K)[x.ravel()[ids]]
  def unpack(w):
   return (w[:sz*hidden].reshape(sz,hidden),w[sz*hidden:(sz+1)*hidden],
     w[(sz+1)*hidden:-K].reshape(hidden,K),w[-K:])
  def objective(w):
   A,b,C,d=unpack(w);h=np.tanh(X@A+b);z=h@C+d
   p=softmax(z,axis=-1);delta=(p-Y)/len(X);early=(delta@C.T)*(1-h*h)
   loss=np.mean(logsumexp(z,axis=1)-(z*Y).sum(1))+1e-3*(w@w)
   g=np.r_[(X.T@early).ravel(),early.sum(0),(h.T@delta).ravel(),delta.sum(0)]+2e-3*w
   return loss,g
  fit=minimize(objective,np.random.default_rng(seed+119).normal(0,.11,count),jac=True,method='L-BFGS-B',options={'maxiter':125})
  A,b,C,d=unpack(fit.x);np.savez(f'weights/direct-{seed}-{frac:g}.npz',A=A,b=b,C=C,d=d)
  for i,mode in enumerate(('correlated','independent','flip','independent_to_copy')):
   m=genmodel(D,K,mode);tx,tu,ty=sample(np.random.default_rng(198000+seed*19+i),D,m,200,12,.28)
   p,_,_=query(m,D,tu,ty,2,5);q=softmax(np.tanh(features(tu,ty)@A+b)@C+d,axis=-1)
   rows.append(dict(seed=seed,frac=frac,test=mode,labels=len(X),parameters=count,optimizer_converged=fit.success,
                    marginal_KL=marg_kl(p,q),brier=np.mean((q-np.eye(K)[tx])**2)))
with open('results/direct-neural.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
