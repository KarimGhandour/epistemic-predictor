"""Chronological grammar learning with a controlled latent dependence shift."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from epistemic.ear002.ea006_learning import state_hash
from epistemic.ear002.ea006d_composition import (
    STATES,
    GrammarLog,
    GrammarTruth,
    public_semantics,
    sample_grammar,
)
from epistemic.ear002.ea006d_grammar_learning import GrammarModel, pack, predict_grammar
from epistemic.ear002.ea006e_online import offered_distribution, sampled_rows


def protected_atoms(context):
    return ((context.atoms[..., :2, 3] > .5).all(-1) & (context.actions[..., 0] < .5)
            & (context.actions[..., 1] == 0))


def physical_masses(context, rho):
    """Condition a mixture of independent and common-shock physical states on public cues."""
    features = context.atoms[:, 0, :, :3].astype(float)
    prior = expit(1.15*features[..., 0])
    likelihood = np.where(features[..., 1] > .5, features[..., 2], 1-features[..., 2])
    p = prior*likelihood/(prior*likelihood+(1-prior)*(1-likelihood))
    rates, states = p[:, None, :], STATES[None, :, :]
    independent = np.where(states, rates, 1-rates).prod(-1)
    lower = np.where(states, 0., rates).max(-1)
    upper = np.where(states, rates, 1.).min(-1)
    coupled = np.maximum(0., upper-lower)
    return (1-rho)*independent + rho*coupled


def grammar_world(seed, n, regime, candidates, rho):
    log, old = sample_grammar(seed, n, "id" if regime == "dependent" else regime, candidates)
    ctx = log.context
    if regime != "dependent":
        return ctx, old, old.probability
    mass = physical_masses(ctx, rho)
    effort, default = ctx.actions[..., 0], ctx.actions[..., 1] > .5
    delta = (ctx.atoms[..., 3, None] > .5) ^ STATES.T
    slot = (delta * np.array([8, 4, 2, 1])[None, None, :, None]).sum(-2)
    rule = public_semantics(ctx.tokens)[np.arange(n)[:, None, None], slot]
    lo, hi = .025 + .045*effort, .82 + .145*effort
    q = np.where(default, 0., lo+(hi-lo)*(mass[:, None, :]*rule).sum(-1))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 69031]))
    chosen = (rng.random(n)[:, None] >= mass.cumsum(-1)).sum(-1).clip(max=15)
    latent_rule = rule[np.arange(n)[:, None], np.arange(candidates), chosen[:, None]]
    y0, y1 = .01+.02*effort, .22+.20*effort
    h = (rng.random(q.shape) < np.where(latent_rule, hi, lo)) & ~default
    d = (rng.random(q.shape) < (.08+.62*h)) & ~default
    y = (rng.random(q.shape) < np.where(h, y1, y0)) & ~default
    outcome = np.stack((old.outcome[..., 0], h, d, y), -1).astype(np.uint8)
    truth = old.probability.copy()
    truth[..., 1] = q
    truth[..., 2] = np.where(default, 0., .08+.62*q)
    truth[..., 3] = np.where(default, 0., y0+(y1-y0)*q)
    return ctx, GrammarTruth(truth, outcome, old.depth, old.combination), old.probability


def grammar_collect(context, truth, forecast, cap, epsilon, seed):
    if forecast is None:
        distribution = np.full(context.actions.shape[:2], 1/context.actions.shape[1])
    else:
        feasible = ((forecast[..., 1] <= cap) & ~protected_atoms(context)) | (context.actions[..., 1] > .5)
        distribution = offered_distribution(forecast[..., 0], epsilon, feasible)
    draws = np.random.default_rng(seed).random(len(distribution))
    acted = (draws[:, None] >= distribution.cumsum(1)).sum(1).clip(max=distribution.shape[1]-1)
    pick = np.arange(len(acted)), acted
    return GrammarLog(context, acted, truth.outcome[pick][:, :2].copy()), distribution, truth.probability[pick], truth.outcome[pick]


class GrammarLearner:
    """Incremental proper-score training on previously executed actions only."""

    def __init__(self, kind, width, seed, settings):
        torch.manual_seed(seed)
        self.model = GrammarModel(kind, width)
        self.rng = np.random.default_rng(seed+351)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings["lr"], weight_decay=settings["decay"])
        self.settings = settings
        self.kind = kind
        self.history = []
        self.updates = 0

    def train(self, log, steps):
        if type(log) is not GrammarLog:
            raise TypeError("verified factual grammar log required")
        self.history.append((pack(log.context, self.kind == "G2", "cpu", selected=log.executed),
                             torch.tensor(log.observed, dtype=torch.float32)))
        inputs = [torch.cat(x) for x in zip(*(item[0] for item in self.history), strict=True)]
        labels = torch.cat([item[1] for item in self.history])
        n, recent = len(labels), len(log.executed)
        for _ in range(steps):
            idx = sampled_rows(self.rng, n, recent, self.settings["batch"])
            self.optimizer.zero_grad(set_to_none=True)
            p = self.model(*(x[idx] for x in inputs))
            loss = F.binary_cross_entropy_with_logits(p, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3.)
            self.optimizer.step()
        self.updates += steps

    def predict(self, context):
        self.model.eval()
        return predict_grammar(self.model, context)

    def hash(self):
        return state_hash(self.model)
