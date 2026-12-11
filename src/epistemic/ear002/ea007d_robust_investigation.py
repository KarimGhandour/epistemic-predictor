"""Finite investigation with a persistent latent observation law."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import xlogy

STOP = ()
METHODS = (
    "stop","static","random","nominal_greedy","nominal_recurrent","information",
    "calibration_first","bayes","maximin","minimax_regret","ambiguity","rectangular","law_aware",
)
COST = {"observe": .032, "cross_check": .046, "calibrate": .023, "think": .009, "expand": .019}
CASES = tuple(f"K{i}" for i in range(11))
HAZARD = np.repeat(np.arange(2),3)
NOISE = np.tile(np.arange(3),2)
SHARED_MASS = np.array([.14,.17,.69])


@dataclass(frozen=True)
class Law:
    name: str
    prior: np.ndarray
    risk: np.ndarray
    kernels: dict[str,np.ndarray]


@dataclass(frozen=True)
class Fixture:
    declared: tuple[Law,...]
    actual: Law
    deferred: int = 0
    approximate: bool = False
    irrelevant: bool = False


def rate(r):
    return np.where(HAZARD,r,1-r)


def binary(p):
    return np.stack((1-p,p),axis=-1)


def law(name, *, high=.41, values=(.045,.415), verify=True, alias=False):
    modes = {"positive":.86,"negative":.14,"weak":.60,"coupled":.86,"excluded":.08,"context":.29}
    observe = rate(modes[name])
    other = rate(.69 if not alias or name!="negative" else .31)
    if name in ("coupled","excluded"):
        observe = HAZARD ^ (NOISE==0) ^ (name=="excluded")
        other = HAZARD ^ (NOISE<2) ^ (name=="excluded")
    identify = .85 if verify else 0.
    if name in ("negative","context"):
        calibration = np.array([0.,identify,1-identify])
    else:
        strength = identify*(.43 if name=="weak" else 1.)
        calibration = np.array([strength,0.,1-strength])
    return Law(name,np.where(HAZARD,high,1-high)*np.tile(SHARED_MASS,2),
               np.asarray(values)[HAZARD],
               {"observe":binary(observe),"cross_check":binary(other),
                "calibrate":np.tile(calibration,(len(HAZARD),1))})


def fixture(case):
    if case not in CASES:
        raise ValueError(case)
    standard = (law("positive"),law("negative"),law("weak"))
    if case in ("K0","K3","K6"):
        return Fixture(standard,standard[int(case=="K3")],
                       deferred=1 if case=="K6" else 0)
    if case in ("K1","K2"):
        return Fixture(standard,standard[2 if case=="K1" else 1])
    if case=="K4":
        correlated = law("coupled")
        return Fixture((*standard,correlated),correlated)
    if case=="K5":
        context = law("context")
        return Fixture((*standard,context),context)
    if case=="K7":
        rivals = tuple(law(k,high=.5,verify=False,alias=True) for k in ("positive","negative"))
        return Fixture(rivals,rivals[1])
    if case=="K8":
        return Fixture(standard,law("excluded"))
    if case=="K9":
        same_decision = tuple(law(k,values=(.035,.072)) for k in ("positive","negative"))
        return Fixture(same_decision,same_decision[1],irrelevant=True)
    mismatched = law("negative",high=.58,values=(.07,.51))
    return Fixture((*standard,mismatched),mismatched,deferred=1,approximate=True)


def rival_posterior(prior,reliability,reassuring=True):
    """Posterior probabilities of the latent binary hazard under opposite orientation."""
    agree = reliability if reassuring else 1-reliability
    return np.array([prior*(1-agree)/(prior*(1-agree)+(1-prior)*agree),
                     prior*agree/(prior*agree+(1-prior)*(1-agree))])


def budget(history,limit):
    names = [action for action,_ in history]
    return (limit[0]-len(names),limit[1]-names.count("calibrate"),
            limit[2]-sum(name in ("think","expand") for name in names))


class Planning:
    """Optimize declared model vectors and expose only observable histories."""

    def __init__(self,models,options,*,deferred=0,approximate=False):
        self.models = models
        self.opts = options
        self.deferred = deferred
        self.approximate = approximate
        self.costs = COST
        self.model_prior = np.array(options.get("model_prior", np.ones(len(models))),dtype=float)
        if len(self.model_prior)!=len(models):
            self.model_prior = np.ones(len(models))
        self.model_prior /= self.model_prior.sum()
        self.belief = lru_cache(maxsize=2048)(self.belief)
        self.available = lru_cache(maxsize=2048)(self.available)
        self.enumerated = lru_cache(maxsize=2048)(self.enumerated)
        self.leaf = lru_cache(maxsize=2048)(self.leaf)
        self.rectangular = lru_cache(maxsize=2048)(self.rectangular)

    def available(self,h):
        steps,labels,compute = budget(h,self.opts["budget"])
        if steps<=0:
            return ()
        names = {k for k,_ in h}
        return ("observe","cross_check",*(("calibrate",) if labels else ()),
                *(("think",) if compute and self.approximate and "think" not in names else ()),
                *(("expand",) if compute and self.deferred and "expand" not in names else ()))

    def belief(self,h):
        mass = np.stack([m.prior.copy() for m in self.models])
        for action,outcome in h:
            if action in ("think","expand"):
                continue
            mass *= np.stack([m.kernels[action][:,outcome] for m in self.models])
        return mass

    def active_models(self,h):
        active = np.ones(len(self.models),dtype=bool)
        if self.deferred and not any(k=="expand" for k,_ in h):
            active[-self.deferred:] = False
        return active & (self.belief(h).sum(1)>0.)

    def q_by_model(self,h):
        mass = self.belief(h)
        total = mass.sum(1)
        return np.divide((mass*np.stack([k.risk for k in self.models])).sum(1),total,
                         out=np.zeros_like(total),where=total>0.)

    def weights(self,h):
        mass = self.belief(h).sum(1)*self.active_models(h)*self.model_prior
        return mass/mass.sum() if mass.sum()>0 else np.full(len(mass),1./len(mass))

    def report(self,h,mode):
        q = self.q_by_model(h)
        active = self.active_models(h)
        if mode=="nominal":
            result = q[0] if self.belief(h)[0].sum()>0 else 1.
        elif mode=="upper":
            result = float(q[active].max()) if active.any() else 1.
        else:
            result = float(q@self.weights(h))
        return min(1.,float(np.ceil(result/.10)*.10)) if self.approximate and not any(k=="think" for k,_ in h) else result

    def approve(self,q):
        return (q<=self.opts["eta"]) & (self.opts["success"]-self.opts["penalty"]*q>self.opts["fallback"])

    def leaf(self,h,mode):
        choice = self.approve(self.report(h,mode))
        q = self.q_by_model(h)
        return self.opts["success"]-self.opts["penalty"]*q if choice else np.full(len(q),self.opts["fallback"])

    def children(self,h,action):
        size = 3 if action=="calibrate" else 2 if action in ("observe","cross_check") else 1
        children = [(*h,(action,j)) for j in range(size)]
        a = np.stack([self.belief(c).sum(1) for c in children])
        mass = self.belief(h).sum(1)
        probabilities = np.divide(a,mass[None,:],out=np.zeros_like(a),where=mass[None,:]>0.)
        return children,probabilities

    def enumerated(self,h,mode):
        """Return every complete contingent tree and its conditional utility by law."""
        values = [self.leaf(h,mode)]
        trees = [STOP]
        for action in self.available(h):
            children,p = self.children(h,action)
            options = [self.enumerated(c,mode) for c in children]
            indices = list(product(*(range(len(tree)) for _,tree in options)))
            index = np.asarray(indices)
            stacked = sum(option[0][index[:,j]]*p[j] for j,option in enumerate(options))
            values.extend(stacked-self.costs[action])
            trees.extend((action,tuple(options[j][1][i] for j,i in enumerate(row))) for row in indices)
        return np.asarray(values),tuple(trees)

    def rectangular(self,h,mode):
        active = self.belief(h).sum(1)>0
        if not active.any():
            return self.opts["fallback"],STOP
        value = [(float(self.leaf(h,mode)[active].min()),STOP)]
        for action in self.available(h):
            children,p = self.children(h,action)
            continuations = [self.rectangular(c,mode) for c in children]
            estimates = np.asarray([pair[0] for pair in continuations])
            score = float((estimates@p[:,active]).min()-self.costs[action])
            value.append((score,(action,tuple(pair[1] for pair in continuations))))
        return max(value,key=lambda x:x[0])

    def score_rectangular(self,h,tree,mode):
        active = self.belief(h).sum(1)>0
        if not active.any():
            return self.opts["fallback"]
        if tree==STOP:
            return float(self.leaf(h,mode)[active].min())
        action,plans = tree
        children,p = self.children(h,action)
        utilities = [self.score_rectangular(c,plan,mode) for c,plan in zip(children,plans,strict=True)]
        return float((np.asarray(utilities)@p[:,active]).min()-self.costs[action])

    def greedy(self,h,mode):
        weights = np.eye(len(self.models))[0] if mode=="nominal" and self.active_models(h)[0] else self.weights(h)
        options = [(float(self.leaf(h,mode)@weights),STOP)]
        for action in self.available(h):
            children,p = self.children(h,action)
            gains = sum(self.leaf(c,mode)*pr for c,pr in zip(children,p,strict=True))-self.costs[action]
            options.append((float(gains@weights),(action,(STOP,)*len(children))))
        return max(options,key=lambda v:v[0])[1]

    def local_tree(self,h,method,mode):
        if not self.available(h):
            return STOP
        weights = self.weights(h)
        def ambiguity(history):
            active = self.active_models(history)
            decisions = self.approve(self.q_by_model(history)[active])
            return float(decisions.min()!=decisions.max()) if len(decisions) else 0.
        def entropy(history):
            x = self.belief(history)*self.active_models(history)[:,None]
            probability = x/x.sum() if x.sum()>0 else x
            return -float(xlogy(probability,probability).sum())
        statistic = entropy if method=="information" else ambiguity
        scores = []
        for action in self.available(h):
            children,p = self.children(h,action)
            gain = statistic(h)-sum(float(pr@weights)*statistic(c) for c,pr in zip(children,p,strict=True))
            scores.append(gain-self.costs[action])
        if max(scores)<=1e-10:
            return STOP
        action = self.available(h)[int(np.argmax(scores))]
        children,_ = self.children(h,action)
        return action,tuple(self.local_tree(c,method,mode) for c in children)

    def law_reference(self,h,active_only=False):
        estimates = []
        for law_model in self.models:
            ref = Planning((law_model,),self.opts)
            v,_ = ref.enumerated(h,"nominal")
            estimates.append(float(v.max()))
        scores = np.asarray(estimates)
        return scores[self.active_models(h)] if active_only else scores


def static_tree(planner,h,sequence):
    if not sequence or sequence[0] not in planner.available(h):
        return STOP
    action = sequence[0]
    children,_ = planner.children(h,action)
    return action,tuple(static_tree(planner,c,sequence[1:]) for c in children)


def expected(planner,actual,tree,mode,h=(),mass=None):
    """Evaluate a complete policy under an independent law. No access flows back."""
    if mass is None:
        mass = actual.prior
    if tree==STOP:
        action = planner.approve(planner.report(h,mode))
        payoff = (planner.opts["success"]-planner.opts["penalty"]*actual.risk if action else
                  np.full_like(actual.risk,planner.opts["fallback"]))
        return np.array([mass@payoff,mass@actual.risk*action,mass.sum()*action,0.])
    action,branches = tree
    kernel = actual.kernels.get(action,np.ones((len(actual.risk),1)))
    value = sum(expected(planner,actual,subtree,mode,(*h,(action,j)),mass*kernel[:,j])
                for j,subtree in enumerate(branches))
    value[0]-=mass.sum()*planner.costs[action]
    value[3]+=mass.sum()*planner.costs[action]
    return value


def policies(planner,actual):
    laws = planner.models
    bm,bt = planner.enumerated((),"bayes")
    rv,rt = planner.enumerated((),"upper")
    nv,nt = planner.enumerated((),"nominal")
    ref_value = planner.law_reference(())
    risk_active = np.ones(len(laws),dtype=bool)
    # Deferred support is available to the adversary at precommitment; EXPAND changes the working report.
    max_utility = rv[:,risk_active].min(1)
    min_regret = (ref_value[None,:]-rv).max(1)
    potential_static = [()]
    keys = planner.available(())
    potential_static.extend((a,) for a in keys)
    potential_static.extend(product(keys,repeat=2))
    static = [static_tree(planner,(),k) for k in potential_static]
    st = max(static,key=lambda t:expected(planner,laws[0],t,"nominal")[0])
    cal = STOP
    if "calibrate" in keys:
        children,_ = planner.children((),"calibrate")
        cal = "calibrate",tuple(planner.greedy(h,"bayes") for h in children)
    law_planner = Planning((actual,),planner.opts)
    true_value,true_trees = law_planner.enumerated((),"nominal")
    group = {
        "stop":(planner,STOP,"nominal"),
        "static":(planner,st,"nominal"),
        "nominal_greedy":(planner,planner.greedy((),"nominal"),"nominal"),
        "nominal_recurrent":(planner,nt[np.argmax(nv[:,0])],"nominal"),
        "information":(planner,planner.local_tree((),"information","bayes"),"bayes"),
        "calibration_first":(planner,cal,"bayes"),
        "bayes":(planner,bt[np.argmax(bm@planner.model_prior)],"bayes"),
        "maximin":(planner,rt[np.argmax(max_utility)],"upper"),
        "minimax_regret":(planner,rt[np.argmin(min_regret)],"upper"),
        "ambiguity":(planner,planner.local_tree((),"ambiguity","upper"),"upper"),
        "rectangular":(planner,planner.rectangular((),"upper")[1],"upper"),
        "law_aware":(law_planner,true_trees[np.argmax(true_value[:,0])],"nominal"),
    }
    return group, {"trees_per_mode":len(nt),"min_persistent_value":float(max_utility.max()),
                   "rectangular_value":planner.rectangular((),"upper")[0],
                   "law_specific_reference":ref_value.tolist(),
                   "max_reference_regret":float(min_regret.min())}


def stagewise_counterexample():
    branch_mass = np.array([.5,.5])
    rewards = np.eye(2)
    return {"branch_mass":branch_mass.tolist(),"terminal_value_by_law":rewards.tolist(),
            "persistent":float((rewards@branch_mass).min()),
            "stagewise":float(branch_mass@rewards.min(0)),"safe_alternative":.30}
