"""Exact observational equivalence under two different controlled generators."""
import json
import numpy as np
from scipy.special import expit,ndtr
rng=np.random.default_rng(128220)
M=4000
out={}
# Two indistinguishable factorizations of P(X,Y), fair roots, crossover .2.
# The observed pair law is symmetric, so measuring more such pairs gives no update.
h=rng.integers(2,size=M); root=rng.integers(2,size=(M,24)); other=root^(rng.random((M,24))<.2)
x=np.where(h[:,None]==1,root,other);y=np.where(h[:,None]==1,other,root)
passive=np.where(x==y,.4,.1)
assert np.array_equal(passive,np.where(y==x,.4,.1))
probs=np.array([.5,.8]); probe=rng.random(M)<probs[h]
posterior=expit(np.where(probe,np.log(.8/.5),np.log(.2/.5)))
out["binary_causal_direction"]=dict(passive_likelihood_bayes_factor=1.,prior_brier=.25,queried_brier=float(np.mean((posterior-h)**2)),
    exact_queried_brier=float(.65*(.8/1.3)*(1-.8/1.3)+.35*(.2/.7)*(1-.2/.7)),simulated_panels=M,
    action='offline do(X=1), read Y',observed_pairs_per_trial=x.shape[1])
# Alternating-sign transformation maps signed AR(+rho) to AR(-rho) with symmetric innovations.
# Sensors measuring magnitude leave the entire passive likelihood unchanged.
rho=.7; sig=.42
h=rng.integers(2,size=M); signs=2*h-1; z=rng.normal(size=M)
abs_trace=[]
for _ in range(24):
 z=rho*signs*z+rng.normal(0,sig,M);abs_trace.append(abs(z))
# A standardized, simulated phase reset fixes z_0=1; read sign at t=1.
b=rng.normal(signs*rho,sig)>0;p=float(ndtr(rho/sig))
posterior=np.where(b,p,1-p)
out["ar_sign_from_unsigned_sensor"]=dict(passive_likelihood_bayes_factor=1.,prior_brier=.25,queried_brier=float(np.mean((posterior-h)**2)),
    exact_queried_brier=p*(1-p),simulated_panels=M,action='offline positive reset and signed read',observations_per_trial=len(abs_trace))
print(json.dumps(out,indent=2))
