"""Exact shared-label width plus paired, synthetic mesh multicast controls."""
import argparse,csv,json,math,time
from collections import Counter
from pathlib import Path
from itertools import combinations
import numpy as np

def halfper(points):
    ps=sorted(set(points))
    if len(ps)<2:return 0.
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def lower(items):
        h=[]
        for p in items:
            while len(h)>1 and cross(h[-2],h[-1],p)<=0:h.pop()
            h.append(p)
        return h
    h=lower(ps)[:-1]+lower(reversed(ps))[:-1]
    return sum(math.dist(a,b) for a,b in zip(h,h[1:]+h[:1]))/2

def l1(a,b):return abs(a[0]-b[0])+abs(a[1]-b[1])

def mst(pts):
    todo=list(pts[1:]);seen=[pts[0]];w=0
    while todo:
        d,j=min((l1(a,b),j) for a in seen for j,b in enumerate(todo))
        w+=d;seen.append(todo.pop(j))
    return w

def links(pts):
    root=pts[0]; edges=set()
    for end in pts[1:]:
        x,y=root
        while x!=end[0]:
            z=x+(1 if end[0]>x else -1);edges.add(tuple(sorted(((x,y),(z,y)))));x=z
        while y!=end[1]:
            z=y+(1 if end[1]>y else -1);edges.add(tuple(sorted(((x,y),(x,z)))));y=z
    return edges

def route(pts):return len(links(pts))

def architecture(T):
    """One prior/transition module t, two sensor modules per t, one final readout.
    Hidden label X_t occurs at its incoming and outgoing factors plus both sensors."""
    return 3*T+1,[(tuple((t,T+2*t,T+2*t+1,t+1 if t<T-1 else 3*T)),1) for t in range(T)]

def problem(seed,n,kind):
    r=np.random.default_rng(seed)
    if kind=='hmm': n,edges=architecture(n)
    else:
        edges=[]
        for _ in range(2*n):
            k=int(r.integers(2,6)); ids=tuple(map(int,r.choice(n,k,replace=False)))
            edges.append((ids,int(r.integers(1,6))))
    width=4 if kind=='generic' else math.ceil(math.sqrt(n))
    return r,[(i%width,i//width) for i in range(n)],edges

def trial(seed,n,steps,kind):
    r,slots,edges=problem(seed,n,kind)
    initial=r.permutation(len(slots)).tolist()
    swaps=r.integers(0,len(slots),size=(steps,2)).tolist()
    f={'width':halfper,'clique':lambda p:sum(l1(a,b) for a,b in combinations(p,2)),
       'clique_degree':lambda p:sum(l1(a,b) for a,b in combinations(p,2))/(len(p)-1),
       'mst':mst,'cut_capacity':lambda p:1.,'route_aware':route}
    def score(p,fn):return sum(w*fn([slots[p[i]] for i in edge]) for edge,w in edges)
    # HMM-only locality heuristic, no oracle or outcomes: t-major blocks.
    if kind=='hmm':
        order=[j for t in range(n) for j in (t,n+2*t,n+2*t+1)]+[3*n]
        # Snake traversal avoids row-edge wrap. Ragged final row sorted locally.
        snake=sorted(range(len(slots)),key=lambda j:(slots[j][1],slots[j][0]*(-1 if slots[j][1]%2 else 1)))
        informed=[0]*len(slots)
        for module,slot in zip(order,snake): informed[module]=slot
    rows=[]
    def record(mode,p,secs,val,n_eval):
        C=Counter()
        for edge,w in edges:
            for bond in links([slots[p[i]] for i in edge]): C[bond]+=w
        return dict(kind=kind,n=n,modules=len(slots),seed=seed,mode=mode,evaluations=n_eval,seconds=secs,
                    objective=val,width=score(p,halfper),payload_bit_hops=sum(C.values()),
                    peak_link_bits=max(C.values()),payload_y_then_x=score(p,lambda pts:route([v[::-1] for v in pts])),layout=p)
    for mode,fn in f.items():
        p=initial[:];start=time.perf_counter();val=score(p,fn)
        for i,j in swaps:
            p[i],p[j]=p[j],p[i];cand=score(p,fn)
            if cand<val-1e-10:val=cand
            else:p[i],p[j]=p[j],p[i]
        rows.append(record(mode,p,time.perf_counter()-start,val,1+steps))
    if kind=='hmm': rows.append(record('topology_snake',informed,0,None,0))
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=250)
    parser.add_argument('--out',type=Path,default=Path('.'));a=parser.parse_args()
    assert halfper([(0,0),(1,0),(1,1),(0,1)])==2
    assert halfper([(0,0),(1,0),(2,0)])==2
    assert mst([(0,0),(1,1)])==route([(0,0),(1,1)])==2
    assert route([(0,0),(2,1),(2,2)])==4
    rows=[row for kind,sizes in [('generic',(12,16)),('hmm',(4,8,16,32))] for n in sizes
          for seed in range(41,49) for row in trial(seed,n,a.steps,kind)]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'placement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result={}
    for kind in ('generic','hmm'):
        result[kind]={}
        for mode in sorted({r['mode'] for r in rows if r['kind']==kind}):
            sel=[r for r in rows if r['kind']==kind and r['mode']==mode]
            baseline=[r for r in rows if r['kind']==kind and r['mode']=='cut_capacity']
            gains=[1-r['payload_bit_hops']/b['payload_bit_hops'] for r,b in zip(sel,baseline)]
            result[kind][mode]=dict(cases=len(sel),mean_bit_hops=float(np.mean([r['payload_bit_hops'] for r in sel])),
                mean_yx=float(np.mean([r['payload_y_then_x'] for r in sel])),mean_peak=float(np.mean([r['peak_link_bits'] for r in sel])),
                mean_fractional_gain=float(np.mean(gains)),worst_fractional_gain=min(gains),
                median_seconds=float(np.median([r['seconds'] for r in sel])))
    (a.out/'placement.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
