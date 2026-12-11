"""Finite audited investigation with separate sensory, verification and compute budgets."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import xlogy

from epistemic.ear002.ea007_identification import RISKS

STATES = np.array(list(product((0,1),repeat=3)),dtype=int)
RISK, ROUTE, EXTRA = STATES.T


@dataclass(frozen=True)
class Procedure:
    cost: float
    resources: tuple[int,...]
    change: str


PROCEDURES = {
    "hint": Procedure(.014,(1,1,0,0,0),"evidence"),
    "probe_0": Procedure(.067,(1,1,1,0,0),"evidence"),
    "probe_1": Procedure(.067,(1,1,1,0,0),"evidence"),
    "nuisance": Procedure(.015,(1,1,0,0,0),"evidence"),
    "blind": Procedure(.016,(1,1,0,0,0),"evidence"),
    "controlled": Procedure(.055,(1,1,1,1,0),"evidence"),
    "detector": Procedure(.065,(1,1,1,0,0),"evidence"),
    "calibrate": Procedure(.019,(1,1,0,1,0),"measurement_assumption"),
    "think": Procedure(.012,(1,0,0,0,1),"computation"),
    "expand": Procedure(.021,(1,0,0,0,1),"hypothesis_family"),
}
STRATEGIES = ("stop","random","static","single","uncertainty","mechanism",
              "information","target_information","greedy","recurrent","compatible_regret","law_aware")
CASES = ("recurrent_needed","greedy_sufficient","adequate","incomplete_compute","calibration","expandable",
         "unsupported","uninformative","wrong_dependence","mixed")


@dataclass(frozen=True)
class Law:
    prior: np.ndarray
    risk: np.ndarray
    likelihood: dict
    offered: tuple[str,...]
    initially_coarse: bool = False
    deferred_hypotheses: bool = False
    supported_mask: tuple[bool,...] = (True,)*len(STATES)


@dataclass(frozen=True)
class State:
    remaining: tuple[int,...]
    history: tuple[tuple[str,int],...] = ()
    computed: bool = True
    expanded: bool = True
    used: tuple[str,...] = ()


def law_pair(case):
    """A declared planning law and an evaluator law, without an individual-world input."""
    target = np.where(RISK,.985,.015)
    likelihood = {
        "hint":np.where(ROUTE,.987,.013),
        "probe_0":np.where(ROUTE==0,target,.5),
        "probe_1":np.where(ROUTE==1,target,.5),
        "nuisance":np.where(EXTRA,.999,.001),
        "blind":np.full(len(STATES),.5),
        "controlled":np.where(RISK,.975,.025),
        "detector":np.where((RISK^EXTRA)>0,.988,.012),
        "calibrate":np.where(EXTRA,.997,.003),
    }
    default = ("hint","probe_0","probe_1","nuisance","blind")
    specs = {
        "recurrent_needed":(.4,default),
        "greedy_sufficient":(.4,("controlled","nuisance","blind")),
        "adequate":(.035,("controlled","nuisance","blind")),
        "incomplete_compute":(.18,("think","blind","nuisance")),
        "calibration":(.4,("calibrate","detector","nuisance","blind")),
        "expandable":(.62,("expand","blind","nuisance")),
        "unsupported":(.62,("blind","nuisance")),
        "uninformative":(.4,default),
        "wrong_dependence":(.4,default),
        "mixed":(.48,("calibrate","detector","nuisance","think")),
    }
    if case not in specs:
        raise ValueError(case)
    high,offered = specs[case]
    if case == "calibration":
        # The nuisance probe remains unrelated to the unknown sign of this detector.
        likelihood["nuisance"] = np.where(ROUTE,.999,.001)
    if case == "uninformative":
        likelihood["probe_0"] = likelihood["probe_1"] = np.full(len(STATES),.5)
    prior = np.where(RISK,high,1-high)/4
    actual = Law(prior,RISKS[RISK],likelihood,offered,case in ("incomplete_compute","mixed"),case=="expandable")
    assumed = actual
    if case == "unsupported":
        assumed = replace(actual,risk=np.full(len(STATES),RISKS[0]))
    if case == "wrong_dependence":
        inverted = {**likelihood,"probe_0":1-likelihood["probe_0"],"probe_1":1-likelihood["probe_1"]}
        actual = replace(actual,likelihood=inverted)
    return assumed,actual


def entropy(probability):
    return float(-xlogy(probability,probability).sum())


class Investigator:
    def __init__(self,law,options):
        self.law = law
        self.options = options
        self.fallback = options["default_utility"]
        self.active = options["active_success"]-options["penalty"]*law.risk
        self.feasible = lru_cache(maxsize=512)(self.feasible)
        self.posterior = lru_cache(maxsize=512)(self.posterior)
        self.forecast = lru_cache(maxsize=512)(self.forecast)
        self.branches = lru_cache(maxsize=512)(self.branches)
        self.plan = lru_cache(maxsize=512)(self.plan)
        self.best_fixed = lru_cache(maxsize=8)(self.best_fixed)

    def start(self, exact=False):
        return State(tuple(self.options["budget"]),computed=exact or not self.law.initially_coarse,
                     expanded=exact or not self.law.deferred_hypotheses)

    def feasible(self,state):
        return tuple(k for k in self.law.offered
                     if k not in state.used
                     and (k!="think" or not state.computed)
                     and (k!="expand" or not state.expanded)
                     and all(x>=y for x,y in zip(state.remaining,PROCEDURES[k].resources,strict=True)))

    def posterior(self,state):
        p = self.law.prior.copy()
        for kind,outcome in state.history:
            rate = self.law.likelihood[kind]
            p *= rate if outcome else 1-rate
        return p/p.sum()

    def selected_model_weights(self,state):
        # The unreduced law remains the reference for a computationally deferred bank.
        full = self.posterior(state)
        allowed = np.array(self.law.supported_mask) & (state.expanded | (RISK==0))
        restricted = full*allowed
        return restricted/restricted.sum()

    def forecast(self,state):
        q = float(self.selected_model_weights(state)@self.law.risk)
        return q if state.computed else float(np.ceil(q/.10)*.10)

    def choice(self,state):
        q = self.forecast(state)
        return int(q<=self.options["eta"] and self.options["active_success"]-self.options["penalty"]*q>self.fallback)

    def terminal(self,state):
        return float(self.posterior(state)@self.active) if self.choice(state) else self.fallback

    def next(self,state,kind,outcome=None):
        if kind not in self.feasible(state):
            raise ValueError(f"unavailable procedure {kind}")
        remaining = tuple(x-y for x,y in zip(state.remaining,PROCEDURES[kind].resources,strict=True))
        if kind in ("think","expand"):
            if outcome is not None:
                raise ValueError("computation cannot produce factual evidence")
            return State(remaining,state.history,state.computed or kind=="think",
                         state.expanded or kind=="expand",(*state.used,kind))
        if outcome not in (0,1):
            raise ValueError("an observed binary result is required")
        return State(remaining,(*state.history,(kind,int(outcome))),state.computed,state.expanded,(*state.used,kind))

    def branches(self,state,kind):
        if kind in ("think","expand"):
            return ((1.,self.next(state,kind)),)
        p = float(self.posterior(state)@self.law.likelihood[kind])
        return ((1-p,self.next(state,kind,0)),(p,self.next(state,kind,1)))

    def one_step(self,state,kind):
        return sum(p*self.terminal(s) for p,s in self.branches(state,kind))-PROCEDURES[kind].cost

    def plan(self,state):
        return max(((self.terminal(state),"STOP"),*
                    ((sum(p*self.plan(s)[0] for p,s in self.branches(state,k))-PROCEDURES[k].cost,k)
                     for k in self.feasible(state))),key=lambda x:x[0])

    def fixed_value(self,state,sequence):
        if not sequence or sequence[0] not in self.feasible(state):
            return self.terminal(state)
        k = sequence[0]
        return sum(p*self.fixed_value(s,sequence[1:]) for p,s in self.branches(state,k))-PROCEDURES[k].cost

    def best_fixed(self,state,maximum=2):
        alternatives = itertools_paths(self.feasible(state),maximum)
        return max(alternatives,key=lambda path:self.fixed_value(state,path))

    def mass_target(self,state):
        p = self.posterior(state)
        unique = np.unique(self.law.risk)
        return np.array([p[self.law.risk==r].sum() for r in unique])

    def eig(self,state,kind,target):
        mass = self.mass_target if target else self.posterior
        return entropy(mass(state))-sum(p*entropy(mass(s)) for p,s in self.branches(state,kind))

    def robust_loss(self,state):
        risk = self.law.risk[self.selected_model_weights(state)>0]
        utility = self.options["active_success"]-self.options["penalty"]*risk
        oracle = np.where(risk<=self.options["eta"],np.maximum(utility,self.fallback),self.fallback)
        return float((oracle-(utility if self.choice(state) else self.fallback)).max())

    def pick(self,method,state,rng,initial):
        available = self.feasible(state)
        if method=="stop" or not available:
            return "STOP"
        if method=="random":
            return str(rng.choice(("STOP",*available)))
        if method in ("static","single"):
            path = self.best_fixed(initial,maximum=2 if method=="static" else 1)
            at = len(state.used)
            return path[at] if at<len(path) else "STOP"
        if method in ("recurrent","law_aware"):
            return self.plan(state)[1]
        greedy = max(((self.terminal(state),"STOP"),*((self.one_step(state,k),k) for k in available)),
                     key=lambda x:x[0])[1]
        if method=="greedy":
            return greedy
        if method=="uncertainty":
            return (available[0] if abs(self.forecast(state)-self.options["eta"])<.065 else "STOP")
        if method=="mechanism":
            return next((k for k in ("think","expand","calibrate") if k in available),greedy)
        if method in ("information","target_information"):
            invest = max(available,key=lambda k:self.eig(state,k,method=="target_information"))
            return invest if self.eig(state,invest,method=="target_information")>1e-9 else "STOP"
        if method=="compatible_regret":
            def loss(k):
                return sum(p*self.robust_loss(s) for p,s in self.branches(state,k))+PROCEDURES[k].cost
            choice = min(available,key=loss)
            return choice if loss(choice)<self.robust_loss(state) else "STOP"
        raise ValueError(method)

    def describe(self,state):
        p = self.selected_model_weights(state)
        q = self.law.risk[p>0]
        all_q = self.law.risk[self.posterior(state)>0]
        return {"predicted_H":self.forecast(state),"posterior_H":float(p@self.law.risk),
                "active_compatible":[float(q.min()),float(q.max())],
                "declared_compatible":[float(all_q.min()),float(all_q.max())],
                "observation_history":state.history,"available_procedures":self.feasible(state),
                "computed":state.computed,"expanded":state.expanded,"remaining":state.remaining,
                "active_hypotheses":np.flatnonzero(p>0).tolist(),"risk_constraint":self.options["eta"],
                "prediction_region_action":self.choice(state)}


def itertools_paths(actions,maximum):
    return ((),*(seq for n in range(1,maximum+1) for seq in product(actions,repeat=n) if len(set(seq))==n))


def variance_decomposition(law):
    p,q = law.prior,law.risk
    groups = [ROUTE==route for route in (0,1)]
    group_mean = [float(p[g]@q[g]/p[g].sum()) for g in groups]
    aleatoric = float(p@(q*(1-q)))
    within = sum(float(p[g]@np.square(q[g]-m)) for g,m in zip(groups,group_mean,strict=True))
    between = sum(float(p[g].sum()*(m-p@q)**2) for g,m in zip(groups,group_mean,strict=True))
    return {"predictive_variance":float((p@q)*(1-p@q)),"aleatoric":aleatoric,
            "within_model_parameter":within,"between_model":between}


def references(options):
    out = {}
    for case in CASES:
        assumed,law = law_pair(case)
        m = Investigator(assumed,options)
        exact = Investigator(law,options)
        initial,full = m.start(),exact.start(exact=True)
        out[case] = {"initial":m.describe(initial),"stop_value":m.terminal(initial),"objective_exact_full":exact.terminal(full),
                     "one_step":{k:m.one_step(initial,k)-m.terminal(initial) for k in m.feasible(initial)},
                     "full_information_gain":{k:m.eig(initial,k,False) for k in m.feasible(initial)},
                     "target_information_gain":{k:m.eig(initial,k,True) for k in m.feasible(initial)},
                     "best_fixed":m.best_fixed(initial),"fixed_value":m.fixed_value(initial,m.best_fixed(initial)),
                     "best_adaptive":list(m.plan(initial)),"variance":variance_decomposition(law)}
    return out
