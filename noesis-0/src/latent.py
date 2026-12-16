"""Exploratory, observation-only Baum–Welch fit with disclosed label naming."""
import csv
from pathlib import Path
import numpy as np
from core import TRUE,generate,obs_counts, factors,forward,predict
from run import scores

def expected(w,u,c):
    P,A,L=factors(w,u,c); B,T=u.shape
    f=forward(P,A,L);z=np.logaddexp(f[:,-1,0],f[:,-1,1]);r=np.zeros_like(f)
    for t in range(T-2,-1,-1):
        v=L[:,t+1]+r[:,t+1]
        r[:,t]=np.logaddexp(A[:,t+1,:,0]+v[:,0,None],A[:,t+1,:,1]+v[:,1,None])
    gamma=np.exp(f+r-z[:,None,None])
    pair=np.exp(f[:,:-1,:,None]+A[:,1:]+(L[:,1:]+r[:,1:])[:,:,None,:]-z[:,None,None,None])
    mu=[gamma[:,0,1].mean()]
    for control in (0,1):
        xi=pair[u[:,1:]==control].sum(axis=0)
        mu.extend(((xi[:,1]+1e-5)/(xi.sum(1)+2e-5)).tolist())
    for state in (0,1):
        concentration=np.einsum('bt,btsv->sv',gamma[:,:,state],c)
        mu.extend(((concentration[:,1]+1e-5)/(concentration.sum(1)+2e-5)).tolist())
    return np.array(mu),z.mean()

def start(seed,u,c):
    rng=np.random.default_rng(seed); trials=[]
    for _ in range(4):
        w=rng.uniform(.13,.87,9);trace=[]
        for k in range(90):
            w,ll=expected(w,u,c);trace.append(float(ll))
        _,ll=expected(w,u,c);trace.append(float(ll))
        assert min(np.diff(trace))>-1e-7
        trials.append((ll,w,trace))
    ll,w,tr=max(trials,key=lambda p:p[0])
    # Assumption known before fitting: channel-0 reading 1 is more likely
    # in the state called 1. Observations alone cannot fix discrete names.
    if w[7]<w[5]:
        w=np.r_[1-w[0],1-w[[2,1,4,3]],w[7:9],w[5:7]]
    return w,ll,tr,[float(t[0]) for t in trials]

def main(output):
    out=Path(output); data=[]
    for seed in (11,19,23,29,31,43):
        _,u,y=generate(np.random.default_rng(seed),1536,8,'id')
        w,ll,tr,finals=start(seed,u,obs_counts(y))
        np.savez(out/'weights'/f"em-{seed}.npz",hmm=w,mean_train_loglik_trace=np.array(tr),all_final_loglik=np.array(finals))
        for i,(mode,T,h) in enumerate([("id",8,4),("composition",8,4),("scale",64,12)]):
            _,u,y=generate(np.random.default_rng(991000+seed*101+i),384,T,mode);c=obs_counts(y)
            p,r,_=predict(TRUE,u,c,h);q,s,_=predict(w,u,c,h)
            data.append(dict(seed=seed,mode=mode,T=T,h=h,train_loglik=ll,
                             marginal_kl=scores(p,q)['kl'],joint_kl=scores(r,s)['kl'],
                             max_cpt_abs=np.max(np.abs(TRUE-w))))
    with (out/'results/latent.csv').open('w') as f:
        z=csv.DictWriter(f,list(data[0]));z.writeheader();z.writerows(data)
    print("observation-only fits:",len(data),'evaluation rows')
if __name__=='__main__':
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else '.')
