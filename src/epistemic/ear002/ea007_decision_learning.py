"""Matched full-information consequence and decision learners for a finite simulator."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from torch import nn

from epistemic.ear002.ea006_learning import state_hash
from epistemic.ear002.ea006d_measurement import ridge_logistic
from epistemic.ear002.ea007_decision_geometry import DecisionSpec

DEFAULT = np.array([.25, 0., 0.], dtype=np.float32)
METHODS = ("factual", "direct", "direct_proxy", "decision", "joint", "tail", "ridge")
SCALAR = DecisionSpec(.9)
TRAIN = (DecisionSpec(.4), SCALAR, DecisionSpec(1.3), DecisionSpec(.4, .7, .28),
         DecisionSpec(.9, 1.1, .36), DecisionSpec(1.3, 1.1, .24))
PANELS = {
    "familiar_scalar": SCALAR,
    "familiar_cap": TRAIN[3],
    "interpolation": DecisionSpec(.67),
    "extrapolation": DecisionSpec(2.15, 1.35),
    "new_threshold": DecisionSpec(.4, .7, .19),
    "new_combination": DecisionSpec(1.3, 1.1, .28),
    "availability": SCALAR,
    "mechanism": TRAIN[3],
}


@dataclass(frozen=True)
class FullPanel:
    public: np.ndarray
    truth: np.ndarray
    labels: np.ndarray
    detector: np.ndarray


def panel(seed, n, draws, shifted=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n,4))
    a = rng.uniform(0, 1, size=(n,4))
    side = rng.choice([-1.,1.], (n,4))
    zone = 1.*(x[:,3] > 0.)
    x0,x1,x2,_ = x.T[..., None]
    surface = rng.random((n,4))
    success = expit(-.35+2.2*a+.70*x0+.65*x2*side-.40*x1**2)
    h = expit(-2.48+3.1*a+1.1*x1+.72*x0*side+.60*x2**2+.37*(x0>0)*side)
    if shifted:
        h += .34*(1-h)*(a<=.61)*(side>0)*(x2>-.2)
    y = .025+.38*h+.12*expit(2*x2*side)-.033*(1-a)
    public = np.stack(np.broadcast_arrays(x0,x1,x2,zone[:,None],a,side,surface,
                                          (np.arange(4)==0)[None,:]), axis=-1).astype(np.float32)
    truth = np.stack((success,h,y),axis=-1).astype(np.float32)
    truth[:,0] = DEFAULT
    d = np.where(a>.67, .045+.10*h, .08+.64*h)
    d[:,0] = 0
    labels = (rng.random((draws,*truth.shape)) < truth).astype(np.uint8)
    # Couple H and Y without changing Y's marginal law.
    p_y = truth[...,2]
    high = np.minimum(.26*(1-truth[...,1]), 1-p_y)
    low = np.minimum(.26*truth[...,1], p_y)
    label_y = np.where(labels[...,1] > 0, p_y+high, p_y-low)
    labels[...,2] = rng.random(label_y.shape) < label_y
    detector = (rng.random((draws,*d.shape)) < d).astype(np.uint8)
    return FullPanel(public, truth, labels, detector)


def basis(x):
    left, right = np.triu_indices(x.shape[-1]-1)
    return np.concatenate((np.ones((*x.shape[:-1],1)), x, x[...,left]*x[...,right]), axis=-1)


class ActionScorer(nn.Module):
    def __init__(self, n_input, width, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_input,width), nn.Tanh(), nn.Linear(width,width),
                                 nn.Tanh(), nn.Linear(width,outputs))

    def forward(self, x):
        return self.net(x)


def encode(spec):
    return (spec.penalty, spec.harm_weight, spec.cap if spec.cap is not None else 0., float(spec.cap is not None))


def add_spec(x, weights):
    return torch.cat((x, weights[:,None,:].expand(-1,x.shape[1],-1)), dim=-1)


def forecast(model, public):
    with torch.inference_mode():
        value = model(torch.from_numpy(public)).sigmoid().numpy()
    value[:,0] = DEFAULT
    return value


def actor_choice(model, public, spec, available):
    with torch.inference_mode():
        x = torch.from_numpy(public)
        settings = torch.tensor([encode(spec)]*len(x), dtype=x.dtype)
        logits = model(add_spec(x,settings)).squeeze(-1).numpy()
    return np.where(available,logits,-np.inf).argmax(-1)


def score_loss(model, x, setting, target, available, kind, options):
    w = torch.stack((torch.ones_like(setting[:,0]), -setting[:,0], -setting[:,1]), -1)
    score = (target*w[:,None,:]).sum(-1)
    feasible = (target[...,1] <= setting[:,None,2]) | (setting[:,None,3] == 0)
    score = torch.where(feasible, score, score[:,:1]-.15)
    oracle = score.masked_fill(~available,-1e3).max(-1).values
    if kind.startswith("direct"):
        preference = model(add_spec(x,setting)).squeeze(-1)
    else:
        logits = model(x)
        predicted = torch.cat((target[:,:1,:],logits[:,1:,:].sigmoid()),dim=1)
        preference = (predicted*w[:,None,:]).sum(-1)/options["temperature"]
        soft_cap = F.logsigmoid((setting[:,None,2]-predicted[...,1])/.065)
        preference = preference + setting[:,None,3]*soft_cap
        factual_loss = F.binary_cross_entropy_with_logits(logits[:,1:,:],target[:,1:,:])
        if kind == "factual":
            return factual_loss
    decision_loss = oracle-(preference.masked_fill(~available,-1e3).softmax(-1)*score).sum(-1)
    if kind == "tail":
        keep = max(1, int(round(len(x)*(1-options["tail_alpha"]))))
        return decision_loss.topk(keep).values.mean()
    if kind == "joint":
        return decision_loss.mean()+options["factual_weight"]*factual_loss
    return decision_loss.mean()


def train(public, labels, detector, kind, seed, options, steps):
    """Train using permitted feature arrays and empirical, equally available outcomes."""
    if kind == "ridge":
        x = basis(public).reshape(-1,basis(public).shape[-1])
        coef = np.stack([ridge_logistic(x,v.ravel(),regularization=.008)
                         for v in np.moveaxis(labels,-1,0)],axis=-1)
        return coef, {"coefficients": int(coef.size), "steps": 0, "training_draws": len(x)}
    y = labels.copy()
    if kind == "direct_proxy":
        y[...,1] = detector
    is_actor = kind.startswith("direct")
    torch.manual_seed(seed)
    model = ActionScorer(public.shape[-1]+4*is_actor,options["width"],1 if is_actor else 3)
    optimizer = torch.optim.AdamW(model.parameters(),lr=options["lr"],weight_decay=.01)
    lens = len(public)
    rng = np.random.default_rng(seed+31)
    x, y = (torch.from_numpy(arr) for arr in (public,y))
    settings = torch.tensor([encode(s) for s in TRAIN],dtype=torch.float32)
    for _ in range(steps):
        rows = rng.integers(lens,size=options["batch"])
        sampled_spec = settings[rng.integers(len(settings),size=len(rows))]
        availability = rng.random((len(rows),public.shape[1])) > .15
        availability[:,0] = True
        loss = score_loss(model,x[rows],sampled_spec,y[rows],torch.from_numpy(availability),kind,options)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
    return model, {"parameters": sum(p.numel() for p in model.parameters()), "steps": steps,
                  "training_draws": options["batch"]*steps, "state_sha256": state_hash(model)}


def ridge_forecast(model, public):
    value = expit(basis(public)@model)
    value[:,0] = DEFAULT
    return value
