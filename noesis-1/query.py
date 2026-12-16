import argparse,json
import numpy as np
from core import *
a=argparse.ArgumentParser(description="Query, audit or revise a NOESIS-1 posterior")
a.add_argument('weights');a.add_argument('case'); args=a.parse_args()
with open(args.case) as f: case=json.load(f)
m=Model.load(args.weights);D=Design(round(np.log2(m.E.shape[1])));u=np.array(case['controls'],int)
if u.ndim!=1 or not len(u) or np.any(u<0) or np.any(u>=len(m.A)):raise ValueError('unknown training control or empty controls')
if not np.all(m.support[u[1:]]):raise ValueError('unsupported intervention in observation trajectory')
report=[]
for extra in ([],case.get('new_observations',[])):
    if not extra and report:continue
    y=dedup(case['observations']+extra,len(u),D.S)
    t=case.get('joint_state',len(m.pi)-1);h=case.get('terminal_window',2)
    p,j,z=query(m,D,u[None],y[None],t,h)
    f=case.get('proposed_controls',[])
    reason=None
    try: pred=future(m,p[0,-1],f).tolist()
    except ValueError as err: pred=None;reason=str(err)
    report.append(dict(unique_observations=int((y>=0).sum()),posterior=p[0].tolist(),joint_state=t,
                       joint_terminal_probability=float(j[0]),log_evidence=float(z[0]),future=pred,
                       intervention_status=reason or "in-model known control; not a causal guarantee"))
print(json.dumps(dict(revisions=report,limits=["fixed measurement mechanism","independent times given state",
 "missingness not modeled as informative","same-ID dedup only", "no guarantee under unmeasured interventions or mechanism shift"]),indent=2))
