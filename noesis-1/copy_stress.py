"""Fixed independent, tabular, directional, exchangeable and learned copy baselines."""
import csv
from itertools import product
import numpy as np
from scipy.special import xlogy
from core import norm
S=5;patterns=np.array(list(product((0,1),repeat=S)));P0=.13
D=np.stack([S-patterns.sum(1),patterns.sum(1)])
def E(w,a,b):
 return w*(a*b**D*(1-b)**(S-D)+(1-a)*b**(S-D)*(1-b)**D)+(1-w)*a**D*(1-a)**(S-D)
grid=np.array(list(product((.05,.25,.45,.65,.85,.95),(.70,.74,.78,.82,.86),(.86,.90,.94,.98))))
grid_probs=np.array([E(*t) for t in grid]);rows=[]
for seed in range(151,163):
 r=np.random.default_rng(seed);table=E(.65,.78,.94)
 Y=(r.random(1000)<P0).astype(int); X=np.array([r.choice(32,p=table[y]) for y in Y])
 C=np.zeros((2,32));np.add.at(C,(Y,X),1)
 pi=(C.sum(1)+1)/(C.sum()+2)
 prob=[norm(C+.5)];names=['joint']
 independence=((C@patterns)+1)/(C.sum(1,keepdims=True)+2)
 prob.append(np.prod(np.where(patterns[None],independence[:,None],1-independence[:,None]),axis=-1));names.append('independent')
 bycount=np.eye(S+1)[patterns.sum(1)]
 count=norm(C@bycount+1)
 prob.append((count/bycount.sum(axis=0))@bycount.T);names.append('count')
 star=np.ones((2,len(patterns)))
 for v in (0,1):
  cond=(patterns[:,0]==v); sub=C[:,cond]; patt=patterns[cond]
  marg=(sub.sum(1)+1)/(C.sum(1)+2)
  aa=(sub@patt[:,1:]+1)/(sub.sum(1,keepdims=True)+2)
  star[:,cond]=marg[:,None]*np.prod(np.where(patt[None,:,1:],aa[:,None],1-aa[:,None]),axis=-1)
 prob.append(star);names.append('directional_star')
 wi=np.argmax(np.sum(C[None]*np.log(grid_probs),axis=(1,2)))
 prob.append(grid_probs[wi]);names.append('learned_copy_mixture')
 # A constrained perfect-copy mixture, never retains oracle fraction.
 e=np.array([E(w,a,1.) for w,a in product((.05,.25,.45,.65,.85,.95),(.70,.74,.78,.82,.86))])
 prob.append(e[np.argmax(np.sum(C[None]*np.log(e),axis=(1,2)))]);names.append('perfect_copy_mixture')
 for regime,w,b in [('matched',.65,.94),('copy_heavy',.95,.94),('independent_heavy',.05,.94),('perfect',.65,1.),('noisier',.65,.83)]:
  truth=E(w,.78,b)*np.array([1-P0,P0])[:,None]; mass=truth.sum(0);p=truth[1]/mass
  for name,obs in zip(names,prob):
   score=norm((obs*pi[:,None]).T)[:,1]
   pkl=np.sum(mass*(xlogy(p,p/score)+xlogy(1-p,(1-p)/(1-score))))
   rows.append(dict(seed=seed,labels=len(Y),rare_true_labels=Y.sum(),regime=regime,model=name,posterior_kl=pkl,
    excess_brier=np.sum(mass*(p-score)**2),high_positive_mass=mass[score>=.9].sum(),
    false_positive_mass=truth[0,score>=.9].sum(),true_positive_mass=truth[1,score>=.9].sum(),
    fitted_copy_weight=grid[wi][0] if name=='learned_copy_mixture' else ''))
with open('results/copy-stress.csv','w') as f:
 z=csv.DictWriter(f,list(rows[0]));z.writeheader();z.writerows(rows)
print(len(rows))
