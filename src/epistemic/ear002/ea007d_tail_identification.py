"""Finite-cell Hidden Tails endpoints, orthogonal scores and revelation value.

The positive-overlap equations are independent implementations of Mansouri (2026),
Appendices A-C, pinned in the EA-007D literature notes.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.special import xlogy
from scipy.stats import beta


@dataclass(frozen=True)
class ObservedCells:
    size: np.ndarray
    verified: np.ndarray
    positive: np.ndarray

    def __post_init__(self):
        if not (np.all(self.size>=self.verified) and np.all(self.verified>=self.positive)
                and np.all(self.positive>=0)):
            raise ValueError("invalid observed cell counts")


def odds_box(p,gamma):
    p = np.asarray(p,dtype=float)
    if gamma<1 or not np.all((0<=p)&(p<=1)):
        raise ValueError("invalid sensitivity parameter or probability")
    return np.stack((p/(p+gamma*(1-p)),gamma*p/(1-p+gamma*p)),axis=-1)


def sensitivity_box(pi,m,gamma):
    pi,m = np.asarray(pi,dtype=float),np.asarray(m,dtype=float)
    if np.any(pi<=0) or np.any(pi>1):
        raise ValueError("positive overlap required")
    return (pi*m)[...,None]+(1-pi)[...,None]*odds_box(m,gamma)


def worst_ratio(m,p0):
    direct = p0*(1-m)/(m*(1-p0))
    return np.maximum(direct,1/direct)


def bounded_cvar(mass,probability,f,alpha):
    f = np.asarray(f,dtype=float)
    probability = np.asarray(probability,dtype=float)
    atoms = np.concatenate((f**2,(1-f)**2))
    weights = np.concatenate((np.asarray(mass)*(1-probability),np.asarray(mass)*probability))
    order = np.argsort(atoms)[::-1]
    ordered = weights[order]
    tail_atoms = np.clip(1-alpha-np.r_[0.,np.cumsum(ordered)[:-1]],0.,ordered)
    return float(tail_atoms@atoms[order]/(1-alpha))


def endpoints(mass,box,f,alpha):
    f = np.asarray(f)
    low = np.where(f<=.5,box[:,0],box[:,1])
    high = np.where(f<=.5,box[:,1],box[:,0])
    return np.array([bounded_cvar(mass,q,f,alpha) for q in (low,high)])


def fixed_gap(mass,box,f,alpha,cut):
    g0,g1 = np.maximum(f**2-cut,0.),np.maximum((1-f)**2-cut,0.)
    return float(mass@(np.diff(box,axis=1)[:,0]*abs(g1-g0))/(1-alpha))


def binomial_interval(success,n,error):
    success,n=np.broadcast_arrays(success,n)
    return np.stack((np.where(success>0,beta.ppf(error/2,success,n-success+1),0.),
                     np.where(success<n,beta.ppf(1-error/2,success+1,n-success),1.)),axis=-1)


def finite_strata_envelope(observed,gamma,alpha=.05):
    """Simultaneously cover the Bernoulli cell rates; target stratum masses are fixed."""
    cells = len(observed.size)
    p = binomial_interval(observed.positive,observed.verified,alpha/(2*cells))
    e = binomial_interval(observed.verified,observed.size,alpha/(2*cells))
    # Lower q increases with both e and p. Upper q decreases with e and increases with p.
    low = e[:,0]*p[:,0]+(1-e[:,0])*odds_box(p[:,0],gamma)[:,0]
    high = e[:,0]*p[:,1]+(1-e[:,0])*odds_box(p[:,1],gamma)[:,1]
    return np.column_stack((low,high)),p,e


def orthogonal_scores(fold_counts,pi_min,mass,f,gamma,*,offset=0.):
    """Cross-fit finite-cell versions of the article's two orthogonal hinge scores.

    After subtracting the shared hinge intercept, the score only needs effective
    probabilities for each endpoint. These signed values are not probabilities.
    """
    if pi_min<=0:
        raise ValueError("score requires declared positive overlap")
    n,r,y = (np.asarray(t,dtype=float) for t in
             (fold_counts.size,fold_counts.verified,fold_counts.positive))
    fit_n,fit_r,fit_y = (a.sum(0)-a for a in (n,r,y))
    base_p=(fit_y+.5)/(fit_r+1.)
    phat = np.clip(base_p+offset,1e-5,1-1e-5)
    nominal_pi = (fit_r+.5)/(fit_n+1.)
    ehat = np.clip(nominal_pi+offset/2,pi_min/2,1.)
    choices = np.stack((np.where(f<=.5,1/gamma,gamma),np.where(f<=.5,gamma,1/gamma)))
    denom = 1+(choices[:,None,:]-1)*phat
    b = choices[:,None,:]*phat/denom
    derivative = choices[:,None,:]/denom**2
    # Equation B.score: the verified contribution is factual, the residual is the score expansion.
    combined = y+(n-r)*b+(1-ehat)/ehat*derivative*(y-r*phat)
    effective = combined.sum(1)/n.sum(0)
    return effective,phat,ehat


def signed_endpoint(mass,effective,f,alpha):
    """Minimize a signed empirical hinge objective on all finite-support kinks."""
    l0,l1 = f**2,(1-f)**2
    thresholds = np.unique(np.r_[0.,l0,l1,1.])
    a,b = np.maximum(l0-thresholds[:,None],0),np.maximum(l1-thresholds[:,None],0)
    score = thresholds[:,None]+((a*mass).sum(1)[:,None]+((b-a)*mass)@effective.T)/(1-alpha)
    at = score.argmin(0)
    return score[at,np.arange(len(at))],thresholds[at]


def retained_interval(mass,pi,p1,gamma,unseen,revealed,f,alpha):
    """Sample plug-in for retained sensitivity, with independent revealed-label contribution."""
    old = odds_box(p1,gamma)
    rem = 1-pi-unseen
    # The retained model stipulates compatibility of the revealed mean as well.
    mean = np.divide(revealed,unseen,out=(p1.copy()),where=unseen>0.)
    compatible = np.clip(mean,old[:,0],old[:,1])
    base = pi*p1+unseen*compatible
    box = base[:,None]+rem[:,None]*old
    clipped = int(((unseen>0) & ((mean<old[:,0]) | (mean>old[:,1]))).sum())
    return endpoints(mass,box,f,alpha),box,clipped


def rank_audits(mass,available,pi,p1,f,cost,gamma,alpha,cut,seed):
    f,pi,p1 = (np.asarray(x,dtype=float) for x in (f,pi,p1))
    size = np.diff(odds_box(p1,gamma),axis=1)[:,0]
    d = abs(np.maximum((1-f)**2-cut,0.)-np.maximum(f**2-cut,0.))
    entropy = -xlogy(f,f)-xlogy(1-f,1-f)
    margin = abs(p1-.23)
    variance = p1*(1-p1)
    basis = np.stack((np.ones(len(f)),f,pi,p1),-1)
    gram = basis.T@(basis*mass[:,None])+.08*np.eye(basis.shape[-1])
    jac = np.linalg.solve(gram,basis.T).T
    relevant = basis.T@(basis*(mass*np.exp(-margin/.075))[:,None])
    estimated_after = np.column_stack(((6*p1)/7,(6*p1+1)/7))
    payoff = np.maximum(0.,.23-estimated_after) @ np.ones(2)
    ev = (1-p1)*np.maximum(0.,.23-estimated_after[:,0])+p1*np.maximum(0.,.23-estimated_after[:,1])
    priorities = {
        "tiv":size*d/((1-alpha)*cost),
        "low_propensity":1/pi,
        "entropy":entropy,
        "variance":f*(1-f),
        "expected_prediction_loss":(1-p1)*f**2+p1*(1-f)**2,
        "boundary":-margin,
        "decision_value":ev-np.maximum(0.,.23-p1)+1e-9*payoff,
        "influence":variance*np.einsum("ij,jk,ik->i",jac,relevant,jac),
    }
    group_order = np.repeat(np.arange(len(f)),available)
    rng = np.random.default_rng(seed)
    random = rng.permutation(group_order)
    original = np.argsort(random,kind="stable")
    rank = np.empty(len(random),dtype=int)
    rank[original] = np.arange(len(random))-np.repeat(np.cumsum(available)-available,available)
    return {"random":random,"stratified":random[np.argsort(rank,kind="stable")],
            **{name:random[np.argsort(-score[random],kind="stable")] for name,score in priorities.items()}}


def paired_sharp(mass,box,a,b,alpha):
    """Sharp paired CVaR contrast over a shared finite-cell outcome kernel."""
    arrays = [(f**2,(1-f)**2) for f in (a,b)]
    supports = [np.unique(np.r_[x,y]) for x,y in arrays]
    beta_tail=1-alpha
    extremes = [np.inf,-np.inf]
    for u,v in product(*supports):
        const,linear,coeff,limit=0.,np.zeros(len(mass)),[],[]
        for sign,t,(l0,l1) in zip((1,-1),(u,v),arrays,strict=True):
            g0,g1 = np.maximum(l0-t,0),np.maximum(l1-t,0)
            const += sign*(t+mass@g0/beta_tail)
            linear += sign*mass*(g1-g0)/beta_tail
            for orientation,flag in ((1,np.greater),(-1,np.greater_equal)):
                i0,i1 = flag(l0,t).astype(float),flag(l1,t).astype(float)
                coeff.append(orientation*mass*(i1-i0))
                limit.append(orientation*(beta_tail-mass@i0))
        for index,sign in enumerate((1,-1)):
            result = linprog(sign*linear,A_ub=np.asarray(coeff),b_ub=np.asarray(limit),
                             bounds=box.tolist(),method="highs")
            if result.success:
                value=const+sign*result.fun
                extremes[index]=(min if index==0 else max)(extremes[index],value)
    return np.asarray(extremes)
