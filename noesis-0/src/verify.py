"""Exact dyadic posterior check and realized label-routing invariance."""
import argparse,ast,csv,json
from collections import defaultdict,deque
from fractions import Fraction
from itertools import product
from pathlib import Path
import numpy as np
from core import generate, obs_counts, predict
from placement import architecture,links

def scores(w,u,c,path):
    """One prior/transition then two emissions per proposition."""
    T=len(path)
    v={}
    for t,a in enumerate(path):
        f=w[0] if t==0 else w[1+2*u[t]+path[t-1]]
        v[t]=f if a else 1-f
        for s in (0,1):
            p=w[5+2*a+s]
            v[T+2*t+s]=(1-p)**int(c[t,s,0])*p**int(c[t,s,1])
    v[3*T]=Fraction(1)
    return v

def transfer(points,label):
    """Single physical label on an exact sender-rooted route tree.
    Returns contents at every routed tile and one charged bit per link."""
    N=defaultdict(list)
    for a,b in links(points):
        N[a].append(b);N[b].append(a)
    seen={points[0]:label}; q=deque([points[0]]); sent=0
    while q:
        a=q.popleft()
        for b in N[a]:
            if b not in seen:
                seen[b]=seen[a];q.append(b);sent+=1
    assert all(seen[p]==label for p in points)
    assert sent==len(links(points)), "route fixture must be a tree"
    return seen,sent

def exact(w,u,c,h,slot_perm=None):
    T=len(u); n,edges=architecture(T)
    w=[Fraction(float(v)) for v in w]
    width=int(np.ceil(np.sqrt(n)))
    slots=[(i%width,i//width) for i in range(n)]
    assignment=None if slot_perm is None else [slots[i] for i in slot_perm]
    Z=Fraction(); joint=Fraction(); marg=[Fraction() for _ in u]; payload=0
    for path in product((0,1),repeat=T):
        if assignment is None:
            p=scores(w,u,c,path)
        else:
            at=[{} for _ in assignment]
            for t,(edge,bits) in enumerate(edges):
                values,charge=transfer([assignment[i] for i in edge],path[t])
                payload+=bits*charge
                for i in edge:
                    at[i][t]=values[assignment[i]]
            # Each factor reads only copies delivered to its own tile.
            p={}
            for t in range(T):
                a=at[t][t]
                f=w[0] if t==0 else w[1+2*u[t]+at[t][t-1]]
                p[t]=f if a else 1-f
                for s in (0,1):
                    m=T+2*t+s; v=w[5+2*at[m][t]+s]
                    p[m]=(1-v)**int(c[t,s,0])*v**int(c[t,s,1])
        d=Fraction(1)
        for f in p.values(): d*=f
        Z+=d
        if all(path[-h:]): joint+=d
        for t,a in enumerate(path):
            if a: marg[t]+=d
    assert Z>0
    return [v/Z for v in marg],joint/Z,payload

def verify(root,output):
    rows=list(csv.DictReader((root/'results/placement.csv').open()))
    cs=[r for r in rows if r['kind']=='hmm' and r['n']=='4' and r['seed']=='41']
    w=np.load(root/'weights/fit-11.npz')['hmm'];x,u,y=generate(np.random.default_rng(8093),8,4,'composition')
    c=obs_counts(y);h=3; diff=0.
    placed=[]
    for i in range(len(u)):
        m,rare,_=exact(w,u[i],c[i],h)
        a,b,_=predict(w,u[i:i+1],c[i:i+1],h)
        diff=max(diff,np.max(abs(np.array([float(z) for z in m])-a[0])),abs(float(rare)-b[0]))
        for r in cs:
            mt,rt,payload=exact(w,u[i],c[i],h,ast.literal_eval(r['layout']))
            assert mt==m and rt==rare
            assert payload//2**len(u[i])==int(r['payload_bit_hops'])
            placed.append(dict(case=i,mode=r['mode'],payload_bits_per_configuration=payload//2**len(u[i])))
    assert diff<1e-12
    # Online update: one fresh, final sensor-0 observation. Verify independent
    # Bayes update using the prior posterior versus recomputing all factors.
    old=predict(w,u,c,h)[0][:,-1]
    newc=c.copy();newc[:,-1,0,1]+=1
    updated=predict(w,u,newc,h)[0][:,-1]
    bayes=old*w[7]/(old*w[7]+(1-old)*w[5])
    update_delta=float(np.max(abs(updated-bayes)));assert update_delta<1e-12
    # Coincident and collinear convention, translation and rotation invariance.
    from placement import halfper
    pts=[(0,0),(2,0),(0,1),(0,0)]
    assert abs(halfper(pts)-halfper([(8-y,7+x) for x,y in pts]))<1e-15
    result=dict(verified_placement_pairs=len(placed),exact_dyadic_max_error=diff,update_bayes_max_error=update_delta,examples=placed,
        scope="Exact for stored binary64 parameters interpreted as dyadics, not a certificate of model correctness.")
    output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='examples'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,default=Path('results/verification.json'))
    a=p.parse_args();verify(a.root,a.out)
