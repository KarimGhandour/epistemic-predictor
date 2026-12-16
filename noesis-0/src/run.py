"""Reproduce training weights and frozen inference evaluations."""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
import scipy
from core import *

def scores(p,q):
    p=np.clip(p,1e-14,1-1e-14);q=np.clip(q,1e-14,1-1e-14)
    return dict(kl=float(np.mean(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q)))),mae=float(np.mean(abs(p-q))))
def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w") as f:
        wr=csv.DictWriter(f,fields);wr.writeheader();wr.writerows(rows)
def bench(fn):
    ts=[]
    for _ in range(5):
        t=time.perf_counter_ns();fn();ts.append(time.perf_counter_ns()-t)
    return np.median(ts)/1e6

def main(out):
    res=out/'results'; wei=out/'weights'; res.mkdir(parents=True,exist_ok=True);wei.mkdir(parents=True,exist_ok=True)
    rows=[]; dups=[]; checks=[]; training=[]
    suite=[("id",8,2),("id",8,4),("composition",8,4),("misspecified",8,4),("scale",16,4),("scale",32,8),("scale",64,12),("scale",128,16)]
    for seed in (11,19,23,29,31,43):
        x,u,y=generate(np.random.default_rng(seed),1536,8,'id')
        W=fit_hmm(seed,x,u,y); D=fit_direct(seed,x,u,obs_counts(y))
        np.savez(wei/f"fit-{seed}.npz",hmm=W,direct_marginal=D[0],direct_joint=D[1])
        training.append(dict(seed=seed,trajectories=len(x),observed=int((y>=0).sum()),
                             n_hmm=9,n_direct=17,train_windows=int(3*len(x))))
        for ix,(mode,T,h) in enumerate(suite):
            # Same trajectories across ID horizon comparisons.
            x,u,y=generate(np.random.default_rng(10000+seed*101+(ix if ix!=1 else 0)),384,T,mode)
            c=obs_counts(y)
            P,R,_=predict(TRUE,u,c,h) if mode!="misspecified" else (*enumerate_worlds(TRUE,u,c,h,True)[:2],None)
            if T<=8 and mode!="misspecified":
                Q,S,F=enumerate_worlds(TRUE,u,c,h)
                assert max(abs(P-Q).max(),abs(R-S).max())<1e-12
                qm,qr,joint=enumerate_worlds(W,u,c,h)
                checks.append(dict(seed=seed,setting=mode,h=h,oracle_error=max(abs(P-Q).max(),abs(R-S).max()),
                                   hmm_joint_tv=np.mean(.5*np.abs(F-joint).sum(1))))
            model=lambda: predict(W,u,c,h)[:2]
            direct_eval=lambda: direct(D,u,c,h)
            p,r=model(); arb=np.array([[0.,0.],[17.,-9.]])
            placed=named_geometry_ablation(W,u,c,h,arb)
            assert np.array_equal(p,placed[0]) and np.array_equal(r,placed[1])
            tail=(R<.01); bands=(R<1e-4)
            for name,fn,(q,s) in [('hmm',model,(p,r)),('direct',direct_eval,direct_eval())]:
                score=scores(P,q);rare=scores(R,s)
                rows.append(dict(seed=seed,setting=mode,T=T,h=h,n=len(x),observations=int((y>=0).sum()),possible_worlds=str(2**T),
                                 model=name,posterior_kl=score['kl'],posterior_mae=score['mae'],joint_kl=rare['kl'],joint_mae=rare['mae'],
                                 tail_n=tail.sum(),deep_tail_n=bands.sum(),mean_oracle_joint=R.mean(),
                                 min_oracle_joint=R.min(),observed_joint_events=np.all(x[:,-h:]==1,axis=1).sum(),
                                 tail_log10_abs=np.mean(abs(np.log10(np.maximum(s[tail],1e-300))-np.log10(R[tail]))) if tail.any() else np.nan,
                                 extreme_tail_log10_abs=np.mean(abs(np.log10(np.maximum(s[bands],1e-300))-np.log10(R[bands]))) if bands.any() else np.nan,
                                 median_query_ms=bench(fn),geometry_exact_delta=0 if name=='hmm' else ''))
        # Submission of one original ID 1/2/4/8/16 times, or renamed copies.
        x,u,y=generate(np.random.default_rng(901000+seed),120,8,'id')
        rng=np.random.default_rng(951000+seed)
        common=rng.random((len(x),15))<(tables(TRUE)[2][x[:,3],0,None])
        for mul in (1,2,4,8,16):
            ev=[(b,t,s,f"{t}/{s}",int(y[b,t,s])) for b,t,s in zip(*np.where(y>=0))]
            known=list(ev);hidden=list(ev);fresh=list(ev)
            eligible=y[:,3,0]>=0
            for b in np.flatnonzero(eligible):
                for k in range(mul-1):
                    val=int(y[b,3,0]); known.append((b,3,0,"3/0",val))
                    hidden.append((b,3,0,f"renamed/{k}",val))
                    fresh.append((b,3,0,f"fresh/{k}",int(common[b,k])))
            C=obs_counts(y);K=canonical(known,len(x),8);X=canonical(hidden,len(x),8);N=canonical(fresh,len(x),8)
            assert np.array_equal(C,K)
            truth_original=predict(TRUE,u,C,4)[0][eligible,3]
            truth_fresh=predict(TRUE,u,N,4)[0][eligible,3]
            for name,fn in [('hmm',lambda c:predict(W,u,c,4)[0]),('direct',lambda c:direct(D,u,c,4)[0])]:
                base=fn(C)[eligible,3]; alias=fn(K)[eligible,3]; mis=fn(X)[eligible,3]; f=fn(N)[eligible,3]
                dups.append(dict(seed=seed,copies=mul,n=int(eligible.sum()),model=name,
                                 disclosed_delta_max=abs(base-alias).max(),hidden_delta_mean=abs(mis-base).mean(),
                                 hidden_kl_vs_correct=scores(truth_original,mis)['kl'],fresh_delta_mean=abs(f-base).mean(),
                                 fresh_kl_vs_correct=scores(truth_fresh,f)['kl']))
    write(res/'inference.csv',rows);write(res/'duplicates.csv',dups);write(res/'exhaustive_checks.csv',checks)
    (res/'training.json').write_text(json.dumps(dict(records=training,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),indent=2))
    print('wrote',len(rows),'inference rows',len(dups),'duplicate rows',len(checks),'exhaustive checks')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('.'));main(p.parse_args().out)
