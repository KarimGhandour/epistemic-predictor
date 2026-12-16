"""Exact categorical Fisher oracle defeats an unqualified pseudoinverse score."""
import json
import numpy as np
T=np.array([.3,.4,.12]); H=1e-5
D=np.array([[-1,-1,1],[1,0,-1],[0,1,-1],[0,0,1.]])
M=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0.]])
def observed(t,w):
 a,b,c=t; p=(1-w)/2*np.array([1-a,a,1-b,b]); z=w*np.array([1-a-b+c,a-c,b-c,c]); return np.r_[z,p] if w else p
out=[]
for w in [0,.0001,.001,.01]:
 p=observed(T,w); J=np.column_stack([(observed(T+H*v,w)-observed(T-H*v,w))/(2*H) for v in np.eye(3)]); J0=np.vstack([w*D,(1-w)/2*M]) if w else M/2
 F=J.T@(J/p[:,None]); F0=J0.T@(J0/p[:,None]); lam,U=np.linalg.eigh(F); null=U[:,lam<=lam[-1]*1e-10]; pinv=np.linalg.pinv(F,rcond=1e-10)
 np.testing.assert_allclose(F,F0,atol=1e-8); assert null.shape[1]==(1 if w==0 else 0)
 result=[]
 for i,g in enumerate(np.eye(3)):
  ng=np.linalg.norm(null.T@g); v=float(g@pinv@g);result.append(dict(query=i,null_overlap=ng,raw_pinv=v,status='unidentified' if ng>1e-8 else 'locally_identifiable',reported_crlb=None if ng>1e-8 else v))
 out.append(dict(joint_measurement_frequency=w,eigenvalues=lam.tolist(),query_results=result))
a,b,c=T; low=max(0,a+b-1);high=min(a,b)
np.testing.assert_array_equal(observed(np.array([a,b,low]),0), observed(np.array([a,b,high]),0))
print(json.dumps(dict(rows=out,global_compatible_joint_range=[low,high]),indent=2))
