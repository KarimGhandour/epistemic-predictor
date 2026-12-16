"""Paired Monte Carlo experiments: exact synthetic controls and scientific limits."""
import csv,json,time
from pathlib import Path
import numpy as np
from core import *
from scipy.special import xlogy

def genmodel(D,K,mode):
    states=np.arange(K);pi=norm(np.linspace(3.,1,K))
    A=np.array([norm(.08+np.eye(K)*.79+np.ones((K,K))*np.roll(pi,shift)[None,:]*.48) for shift in (0,1)])
    v=np.linspace(.12,.86,K)
    p=np.stack([np.clip(v+(s%3-1)*.05,.02,.98) for s in range(D.S)],axis=1)
    E=np.prod(np.where(D.patterns[None],p[:,None],1-p[:,None]),axis=-1)
    if mode in ('correlated','flip','independent_to_copy'):
        if D.S<2:raise ValueError('needs two channels')
        pp=p[:,0,None]*np.ones((K,D.S))
        for k in range(K):
            if mode=='independent_to_copy': rate=.91
            else:rate=.83
            invert=mode=='flip'
            cop=np.zeros(len(D.patterns))
            rest=np.arange(D.S)>=2
            for a in (0,1):
                pattern=D.patterns
                root=(pattern[:,0]==a)
                use=(pattern[:,1]==(1-a if invert else a))
                local=np.prod(np.where(pattern[:,rest],pp[k,rest][None,:],1-pp[k,rest][None,:]),axis=-1)
                cop+=((pp[k,0] if a else 1-pp[k,0])*root*use*local)
            E[k]=(1-rate)*E[k]+rate*cop
    return Model(pi,A,E,np.ones(2,dtype=bool))

def sample(r,D,M,B,T,missing):
    u=r.integers(0,2,(B,T));u[:,0]=0
    K=len(M.pi);x=np.zeros((B,T),int);x[:,0]=r.choice(K,B,p=M.pi)
    for t in range(1,T):
        x[:,t]=(r.random(B)[:,None]>np.cumsum(M.A[u[:,t],x[:,t-1]],axis=-1)[:,:-1]).sum(1)
    idx=(r.random((B,T,1))>np.cumsum(M.E[x],axis=-1)[:,:,:-1]).sum(-1)
    y=np.where(r.random((B,T,D.S))<missing,-1,D.patterns[idx])
    return x,u,y

def marg_kl(p,q):
    return np.mean(np.sum(xlogy(p,p)-xlogy(p,np.maximum(q,1e-300)),axis=-1))
def joint_kl(M,D,u,y,N):
    # KL(P(path|y) || Q(path|y)) via exact expectation under P's smoother.
    c=D.encode(y);zo,f,r,e,s=forward(M,D,u,c);zn,_=forward(N,D,u,c,smooth=False)
    P=norm(f*r);U=(D.compat@M.E.T)[c];V=(D.compat@N.E.T)[c]
    d=(P[:,0]*np.log(M.pi/N.pi)).sum(1)+(P*np.log(U/V)).sum((1,2))
    for t in range(1,u.shape[1]):
        p=f[:,t-1,:,None]*M.A[u[:,t]]*(e[:,t]*r[:,t])[:,None,:]/s[:,t,None,None]
        d+=(p*np.log(M.A[u[:,t]]/N.A[u[:,t]])).sum((1,2))
    return float(np.mean((d+zn-zo)/u.shape[1]))

def run():
    result=[]; trial=[]
    weights=Path('weights'); D=Design(3);T=8;N=420; K=3
    truth=genmodel(D,K,'correlated')
    for seed in (17,31,47,59):
        x,u,y=sample(np.random.default_rng(seed),D,truth,N,T,.28)
        ranks=np.random.default_rng(seed+239).permutation(x.size)
        tests={}
        for i,mode in enumerate(('correlated','independent','flip','independent_to_copy')):
            tr=genmodel(D,K,mode); tx,tu,ty=sample(np.random.default_rng(198000+seed*19+i),D,tr,200,12,.28)
            Q,J,zz=query(tr,D,tu,ty,K-1,5)
            tests[mode]=(tr,tx,tu,ty,Q,J)
        for frac in (0,.001,.005,.01,.02,.05,.10,.25,1.):
            labels=np.full_like(x,-1);n=round(frac*x.size); labels.flat[ranks[:n]]=x.flat[ranks[:n]]
            for fam in ('independent','joint'):
                t=time.perf_counter(); m,ll=fit(D,u,y,labels,K,(0,1),fam,seed+77,restarts=2,steps=22)
                fitsec=time.perf_counter()-t
                if frac in (0,.05,1.):m.save(weights/f'{fam}-{seed}-{frac:g}.npz')
                trial.append(dict(seed=seed,frac=frac,labels=n,family=fam,fit_seconds=fitsec,train_log_evidence=ll))
                for mode,(tr,tx,tu,ty,Q,J) in tests.items():
                    t=time.perf_counter();p,j,z=query(m,D,tu,ty,K-1,5); sec=time.perf_counter()-t
                    tail=J<.01;belief=p.max(-1)>=.95
                    result.append(dict(seed=seed,frac=frac,labels=n,family=fam,test=mode,marg_kl=marg_kl(Q,p),
                        original_brier=np.mean((p-np.eye(K)[tx])**2),joint_kl_per_node=joint_kl(tr,D,tu,ty,m),
                        joint_event_mae=np.mean(abs(j-J)),event_tail_count=tail.sum(),
                        event_tail_log_error=np.mean(abs(np.log10(j[tail])-np.log10(J[tail]))) if tail.any() else np.nan,
                        high_conf_count=belief.sum(),high_conf_errors=(belief&(p.argmax(-1)!=tx)).sum(),
                        nll_per_time=-np.mean(z)/ty.shape[1],inference_seconds=sec))
    for name,out in [('core-training',trial),('core-eval',result)]:
        with open(f'results/{name}.csv','w') as f:
            w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
    print(len(result),'core evaluation rows',flush=True)
if __name__=='__main__':run()
