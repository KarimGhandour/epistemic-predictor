"""Exploratory dependency-complexity scaling: a four-state lifted tensor train."""
import csv,time
import numpy as np
from scipy.special import logsumexp
from core import TRUE,enumerate_worlds,generate,obs_counts,predict,fit_hmm,tables
from run import scores

def fit(seed,x,u,y):
    w=fit_hmm(seed,x,u,y)
    for control in (0,1):
        for last in (0,1):
            mask=(u[:,1]==control)&(x[:,0]==last)
            w[1+2*control+last]=(x[mask,1].sum()+1)/(mask.sum()+2)
    k=(4*u[:,2:]+2*x[:,:-2]+x[:,1:-1]).ravel()
    pos=np.bincount(k,weights=x[:,2:].ravel(),minlength=8)
    tot=np.bincount(k,minlength=8)
    means=np.random.default_rng(seed+283).uniform(.15,.85,8)
    return np.r_[w,(pos+2*means)/(tot+2)]

def ground_truth():
    _,A,_=tables(TRUE); tail=[]
    for b in (0,1):
        for lag in (0,1):
            for last in (0,1):
                tail.append(.43*A[b,last,1]+.57*(.94 if lag else .015))
    return np.r_[TRUE,tail]

def dp(W,u,c,h):
    B,T=u.shape
    pi,A,E=tables(W[:9])
    emit=np.einsum('btsv,ksv->btk',c,np.stack([np.log1p(-E),np.log(E)],axis=-1))
    a=np.arange(4)//2;b=np.arange(4)%2
    pr=W[9:].reshape(2,4)[u]
    # Pair states (previous,current); only matching separator states can join.
    cell=np.broadcast_to(-np.inf,(B,T,4,4)).copy()
    for s in range(4):
        cell[:,:,s,2*b[s]]=np.log1p(-pr[:,:,s])
        cell[:,:,s,2*b[s]+1]=np.log(pr[:,:,s])
    if T<2:raise ValueError('T>=2')
    init=np.log(pi[a])+emit[:,0,a]+np.log(A[u[:,1,None],a,b])+emit[:,1,b]
    f=np.zeros((B,T,4));f[:,1,:]=init
    g=init.copy()
    if h==T:g[:,a==0]=-np.inf
    if h>=T-1:g[:,b==0]=-np.inf
    for t in range(2,T):
        L=emit[:,t,b]
        f[:,t]=L+logsumexp(f[:,t-1,:,None]+cell[:,t],axis=1)
        g=L+logsumexp(g[:,:,None]+cell[:,t],axis=1)
        if t>=T-h:g[:,b==0]=-np.inf
    r=np.zeros_like(f)
    for t in range(T-2,0,-1):
        r[:,t]=logsumexp(cell[:,t+1]+(emit[:,t+1,b]+r[:,t+1])[:,None,:],axis=2)
    z=logsumexp(f[:,-1],axis=1)
    m=np.empty((B,T))
    m[:,1:]=np.exp(logsumexp((f+r)[:,1:,b==1],axis=2)-z[:,None])
    m[:,0]=np.exp(logsumexp((f+r)[:,1,a==1],axis=1)-z)
    return m,np.exp(logsumexp(g,axis=1)-z)

def main():
    rows=[]
    for seed in (11,19,23,29,31,43):
        x,u,y=generate(np.random.default_rng(533000+seed),1536,8,'misspecified')
        w=fit(seed,x,u,y); w1=fit_hmm(seed,x,u,y)
        np.savez(f'weights/lag2-{seed}.npz',lifted=w,first_order_control=w1)
        for T,h in ((8,4),(32,8),(128,16)):
            _,u,y=generate(np.random.default_rng(632000+seed+101*T),384,T,'misspecified');c=obs_counts(y)
            p,r=dp(ground_truth(),u,c,h)
            if T==8:
                a,b,_=enumerate_worlds(TRUE,u,c,h,True)
                assert np.max(np.abs(a-p))<1e-12 and np.max(np.abs(b-r))<1e-12
            for name,fn in [('lag2',lambda:dp(w,u,c,h)),('first_order',lambda:predict(w1,u,c,h)[:2])]:
                times=[]
                for _ in range(3):
                    t=time.perf_counter_ns();q,s=fn();times.append((time.perf_counter_ns()-t)/1e6)
                rows.append(dict(seed=seed,T=T,h=h,model=name,marginal_kl=scores(p,q)['kl'],joint_kl=scores(r,s)['kl'],
                    median_query_ms=np.median(times),n=len(p),capacity=17 if name=='lag2' else 9,
                    active_params=17 if name=='lag2' else 9))
    with open('results/dependency-scale.csv','w') as f:
        cw=csv.DictWriter(f,list(rows[0]));cw.writeheader();cw.writerows(rows)
    print("dependency-scale:",len(rows),"rows")
if __name__=='__main__':main()
