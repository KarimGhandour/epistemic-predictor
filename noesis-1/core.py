"""NOESIS-1: categorical controlled states and masked measurement likelihoods."""
import numpy as np
from dataclasses import dataclass
from itertools import product

def norm(x):
    return x/x.sum(axis=-1,keepdims=True)

class Design:
    def __init__(self,S):
        if not 1<=S<=7: raise ValueError("joint table limited to 7 channels")
        self.S=S;self.patterns=np.array(list(product(range(2),repeat=S)))
        self.masks=np.array(list(product((-1,0,1),repeat=S)))
        self.compat=((self.masks[:,None,:]<0)|(self.masks[:,None,:]==self.patterns)).all(-1).astype(float)
        self.powers=3**np.arange(S-1,-1,-1)
    def encode(self,y):
        if np.shape(y)[-1]!=self.S or not np.all(np.isin(y,[-1,0,1])): raise ValueError("invalid sensor vector")
        return (y+1)@self.powers

@dataclass
class Model:
    pi:np.ndarray
    A:np.ndarray
    E:np.ndarray
    support:np.ndarray
    family:str='joint'
    def save(self,p):
        np.savez(p,pi=self.pi,A=self.A,E=self.E,support=self.support,family=self.family)
    @classmethod
    def load(cls,p):
        with np.load(p,allow_pickle=False) as z:
            return cls(z['pi'],z['A'],z['E'],z['support'],str(z['family']))

def forward(model,D,u,c,anchor=None,force=None,smooth=True):
    B,T=u.shape;K=len(model.pi);A=model.A
    # Likelihood of a partial report is a sum over compatible full vectors.
    emission=(D.compat@model.E.T)[c]
    if anchor is not None:
        emission=emission*((anchor[:,:,None]<0)|(np.arange(K)==anchor[:,:,None]))
    if force is not None:
        state,window=force
        if state<0 or state>=K or window<1 or window>T:raise ValueError('bad joint query')
        emission=emission.copy();emission[:,-window:]*=(np.arange(K)==state)
    F=np.empty_like(emission); scale=np.empty((B,T))
    F[:,0]=model.pi*emission[:,0];scale[:,0]=F[:,0].sum(1);F[:,0]/=scale[:,0,None]
    for t in range(1,T):
        F[:,t]=np.einsum('bi,bij->bj',F[:,t-1],A[u[:,t]])*emission[:,t]
        scale[:,t]=F[:,t].sum(1);F[:,t]/=scale[:,t,None]
    if not np.all(np.isfinite(F)):raise ValueError("measurements inconsistent with model or anchors")
    logz=np.log(scale).sum(1)
    if not smooth:return logz,F
    R=np.ones_like(F)
    for t in range(T-2,-1,-1):
        R[:,t]=np.einsum('bij,bj->bi',A[u[:,t+1]],emission[:,t+1]*R[:,t+1])/scale[:,t+1,None]
    return logz,F,R,emission,scale

def query(model,D,u,y,state,window):
    c=D.encode(y); z,f,r,_,_=forward(model,D,u,c)
    l,_=forward(model,D,u,c,force=(state,window),smooth=False)
    return norm(f*r),np.exp(l-z),z

def future(model,posterior,controls):
    p=np.array(posterior)
    for u in controls:
        if not 0<=u<len(model.A) or not model.support[u]:raise ValueError('unsupported intervention: no training transition for this control')
        p=p@model.A[u]
    return p

def project(E,D):
    p=E@D.patterns
    return np.prod(np.where(D.patterns[None],p[:,None],1-p[:,None]),axis=-1)

def fit(D,u,y,labels,K,controls,family,seed,steps=28,restarts=3,alpha=.8):
    c=D.encode(y);rng=np.random.default_rng(seed);B,T=u.shape
    U=len(controls);support=np.bincount(u[:,1:].ravel(),minlength=U)>0
    if max(u.ravel())>=U or min(u.ravel())<0:raise ValueError('unknown control')
    candidates=[]
    for _ in range(restarts):
        E=norm(rng.gamma(1.5,1,(K,2**D.S)))
        if family=='independent':E=project(E,D)
        m=Model(norm(rng.gamma(2,1,K)),norm(rng.gamma(2,1,(U,K,K))),E,support,family)
        for step in range(steps):
            z,F,R,L,v=forward(m,D,u,c,labels); G=norm(F*R)
            A=np.full_like(m.A,alpha);C=np.zeros((len(D.masks),K))
            np.add.at(C,c.ravel(),G.reshape(-1,K))
            # Conditional expected count of each complete pattern given its observed subset.
            sc=(D.compat@m.E.T)
            CE=m.E*((C/sc).T@D.compat)
            for t in range(1,T):
                Q=(F[:,t-1,:,None]*m.A[u[:,t]]*(L[:,t]*R[:,t])[:,None,:])/v[:,t,None,None]
                np.add.at(A,u[:,t],Q)
            CE=norm(CE+alpha)
            if family=='independent':CE=project(CE,D)
            m=Model(norm(G[:,0].sum(0)+alpha),norm(A),CE,support,family)
        z,_,_,_,_=forward(m,D,u,c,labels)
        candidates.append((z.mean(),m))
    value,m=max(candidates,key=lambda z:z[0])
    # No hidden ground truth for orientation. Disclosed convention: channel 0
    # is monotone in state index; only apply when no named states were supplied.
    if not np.any(labels>=0):
        order=np.argsort(m.E@D.patterns[:,0]);m=Model(m.pi[order],m.A[:,order][:,:,order],m.E[order],support,family)
    return m,float(value)

def dedup(records,T,S):
    y=np.full((T,S),-1); seen={}
    for t,s,id,value in records:
        if not (0<=t<T and 0<=s<S and value in (0,1)):raise ValueError('invalid measurement')
        k=(t,s,value)
        if id in seen and seen[id]!=k:raise ValueError('conflicting evidence identity')
        if id in seen:continue
        seen[id]=k
        if y[t,s]!=-1:raise ValueError('a second measurement of this channel needs its own modeled channel slot')
        y[t,s]=value
    return y
