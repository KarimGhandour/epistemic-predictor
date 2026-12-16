"""Query stored weights using auditable observation records."""
import argparse,json
from pathlib import Path
import numpy as np
from core import canonical,predict,enumerate_worlds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path);p.add_argument("--weights",type=Path,default=Path("weights/fit-11.npz"))
    p.add_argument("--top",type=int,default=0,help="show most likely complete worlds (T <= 15)")
    a=p.parse_args(); data=json.loads(a.case.read_text());T=len(data['controls']);h=data['window']
    if T<1 or not isinstance(h,int) or not 1<=h<=T or any(k not in (0,1) for k in data['controls']):
        p.error("expected T>=1, 1<=window<=T, and all controls binary")
    u=np.array(data['controls'],dtype=int)[None,:]
    c=canonical([(0,*rec) for rec in data['events']],1,T)
    w=np.load(a.weights,allow_pickle=False)['hmm'];m,j,z=predict(w,u,c,h)
    response=dict(times=T,horizon=h,unique_events=int(c.sum()),p_state_1=m[0].tolist(),
                  p_all_1_in_final_window=float(j[0]),log_evidence=float(z[0]),
                  assumptions=["first-order state given supplied controls","independent events given current state",
                               "unchanged reporting lineage must retain original identity","missingness is not modeled"])
    if a.top:
        if a.top<0 or T>15:p.error("--top requires a positive count and T <= 15")
        _,_,pm=enumerate_worlds(w,u,c,h)
        states=np.argsort(-pm[0],kind="stable")[:a.top]
        response["top_worlds"]=[dict(path=[int((s>>i)&1) for i in range(T)],p=float(pm[0,s])) for s in states]
    print(json.dumps(response,indent=2))
if __name__=="__main__":main()
