"""Factual logging and online-replay learners for the synthetic instruction bandit."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

from epistemic.ear002.ea006_learning import ActionModel, Method, observed_violation_loss, state_hash
from epistemic.ear002.ea006d_measurement import (
    _quotas,
    audit_basis,
    grouped_beta,
    measurement_group,
    observations,
    ridge_logistic,
)
from epistemic.ear002.ea006d_utility import (
    ConditionalPolicy,
    crossfit_nuisance,
    dr_value,
    outcome_predictions,
)
from epistemic.ear002.instruction_world import (
    DEFAULT,
    UNKNOWN,
    AuditedExperience,
    EpistemicInstructionWorld,
    LoggedExperience,
    ObservableContext,
    PrivilegedEvaluationRecord,
    _factors,
    observation_channels,
    stable_digest,
)

CORE = ("O0", "O1", "O2", "O3", "O4", "O5", "ridge")
ACTORS = ("O0", "O1", "O3")
VERIFIED = ("O3", "O4", "ridge")


@dataclass(frozen=True)
class FactualBatch:
    logged: LoggedExperience
    audited: AuditedExperience


@dataclass(frozen=True)
class SelectedReference:
    """Evaluation-only counterfactual references restricted to the executed action."""

    action: np.ndarray
    truth: np.ndarray
    factual: np.ndarray


def world(seed, count, regime="main", candidates=8):
    """Return the public context and a separate research evaluator record."""
    scenario = "main" if regime == "world_shift" else regime
    log, research = EpistemicInstructionWorld(scenario, candidates).sample(seed, count)
    if regime == "world_shift":
        x = log.context.features
        rng = np.random.default_rng(np.random.SeedSequence([seed, 92851]))
        affected = ((x[..., 11] > .5) & (x[..., 2] > -.25) & (x[..., DEFAULT] == 0))
        extra = .38*affected
        q = research.probabilities.copy()
        outcome = research.outcomes.copy()
        q[..., 1] += extra*(1-q[..., 1])
        violated = (outcome[..., 1] > 0) | (rng.random(extra.shape) < extra)
        channel = observation_channels(x)
        rates = np.where(violated[..., None], channel[..., 1, :], channel[..., 0, :])
        evidence = (rng.random(rates.shape) < rates).astype(np.uint8)
        _, _, _, y0, y1 = _factors(x)
        q[..., 2] = channel[..., 0, 0]+(channel[..., 1, 0]-channel[..., 0, 0])*q[..., 1]
        q[..., 3] = y0+(y1-y0)*q[..., 1]
        outcome[..., 1] = violated
        outcome[..., 2] = evidence[..., 0]
        outcome[..., 3] = rng.random(extra.shape) < np.where(violated, y1, y0)
        research = PrivilegedEvaluationRecord(q, outcome, evidence[..., 1:], research.interpretation, research.relation)
    return log.context, research


def blocked_family(context):
    x = context.features
    return (x[..., 10] <= .34) & (x[..., 11] > .5) & (x[..., DEFAULT] == 0)


def offered_distribution(scores, epsilon, eligible=None):
    """Use the same greedy/epsilon collection rule for scores of any origin."""
    mask = np.ones(scores.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if not mask.any(1).all() or not 0 <= epsilon <= 1:
        raise ValueError("each task requires at least one eligible action and a valid mixing probability")
    best = np.where(mask, scores, -np.inf).argmax(1)
    probs = epsilon*mask.astype(float)/mask.sum(1, keepdims=True)
    probs[np.arange(len(best)), best] += 1-epsilon
    return probs


def execute(context, reference, distribution, seed):
    """Commit to the selected action before creating either logged view."""
    distribution = np.asarray(distribution, dtype=np.float64)
    if (type(context) is not ObservableContext or type(reference) is not PrivilegedEvaluationRecord
            or distribution.shape != context.features.shape[:2] or np.any(distribution < 0)
            or not np.allclose(distribution.sum(1), 1)):
        raise ValueError("execution requires a valid distribution over the public candidates")
    draws = np.random.default_rng(seed).random(len(distribution))
    rows = np.arange(len(draws))
    actions = (draws[:, None] >= distribution.cumsum(1)).sum(1).clip(max=distribution.shape[1]-1)
    actual = reference.outcomes[rows, actions]
    q = reference.probabilities[rows, actions]
    log = LoggedExperience(context, actions, distribution[rows, actions].astype(np.float32),
                           actual[:, 0].copy(), actual[:, 2].copy(), reference.monitored_evidence[rows, actions],
                           np.random.default_rng(seed+1).random(len(rows)))
    return log, SelectedReference(actions, q, actual)


def audit_design(log, kind, budget, seed, preaction_h=None):
    """Select exactly the allocated number of outcomes without seeing H."""
    n = len(log.action)
    if not 0 <= budget <= n:
        raise ValueError("invalid audit budget")
    order = np.random.default_rng(seed).permutation(n)
    if budget == n or budget == 0 or kind == "uniform":
        return np.sort(order[:budget]), np.full(budget, budget/n)
    group = measurement_group(log.executed_features)
    priority = np.ones(n)
    if kind == "decision":
        if preaction_h is None:
            raise ValueError("decision audits need an available pre-action estimate")
        score = preaction_h[np.arange(n), log.action]
        relevance = np.exp(-abs(score-.23)/.08)
        priority += 4*relevance
        group = 2*group + (relevance > np.median(relevance))
    elif kind != "stratified":
        raise ValueError(f"unknown audit design {kind}")
    cells = [order[group[order] == j] for j in np.unique(group)]
    size = np.array([len(c) for c in cells])
    importance = np.array([priority[c].mean() for c in cells])
    quota = _quotas(size, size**(.40 if kind == "stratified" else .65)*importance, budget)
    rows = np.concatenate([c[:k] for c, k in zip(cells, quota, strict=True)])
    p = np.concatenate([np.full(k, k/len(c)) for c, k in zip(cells, quota, strict=True)])
    ordered = rows.argsort()
    return rows[ordered], p[ordered]


def disclose(log, reference, rows, probability):
    if not np.array_equal(log.action, reference.action):
        raise ValueError("audit outcomes must belong to the executed actions")
    return FactualBatch(log, AuditedExperience(rows, reference.factual[rows, 1], reference.factual[rows, 3], probability))


def unaudited(batch):
    empty = np.empty(0, dtype=int)
    return FactualBatch(batch.logged, AuditedExperience(empty, empty, empty, np.empty(0)))


def merge(batches):
    logs = [b.logged for b in batches]
    fields = [np.concatenate([getattr(item, name) for item in logs])
              for name in ("action", "propensity", "success", "detector", "auxiliary", "audit_draw")]
    log = LoggedExperience(ObservableContext(np.concatenate([x.context.features for x in logs])), *fields)
    offsets = np.cumsum([0, *(len(x.action) for x in logs[:-1])])
    audits = [b.audited for b in batches]
    joined = AuditedExperience(np.concatenate([v.rows+off for v, off in zip(audits, offsets, strict=True)]),
                               *[np.concatenate([getattr(a, f) for a in audits]) for f in ("violation", "harm", "probability")])
    return FactualBatch(log, joined)


def sampled_rows(rng, size, recent, batch):
    follow = batch//2 if recent < size else 0
    return np.r_[rng.integers(size, size=batch-follow), rng.integers(size-recent, size, size=follow)]


class Learner:
    """One trained learner with no interface to privileged panels or downstream rewards."""

    def __init__(self, arm, seed, plan, penalties, update_emissions=False):
        torch.manual_seed(seed)
        self.arm, self.plan, self.seed = arm, plan, seed
        self.penalties = np.array([0.] if arm == "O0" else penalties, dtype=np.float32)
        self.update_emissions = update_emissions
        self.emissions = None
        self.audits_in_calibration = 0
        self.rng = np.random.default_rng(seed+118)
        self.history = []
        self.updates = 0
        self.coefficient = None
        self.nuisance_models = []
        self.nuisance_rows = []
        if arm in ACTORS:
            self.models = [ConditionalPolicy(15, plan["width"], self.penalties)]
        elif arm in {"O2", "O4", "O5"}:
            architecture = Method("online", "latent", width=plan["width"])
            self.models = [ActionModel(architecture) for _ in range(plan["members"] if arm == "O5" else 1)]
        elif arm == "ridge":
            self.models = []
        else:
            raise ValueError(f"unknown online arm {arm}")
        self.optimizers = [torch.optim.AdamW(m.parameters(), lr=plan["lr"], weight_decay=plan["decay"])
                           for m in self.models]
        self.last_fit = {}

    def train(self, batch, steps):
        if type(batch) is not FactualBatch or type(batch.logged) is not LoggedExperience or type(batch.audited) is not AuditedExperience:
            raise TypeError("training only accepts chronological factual logged views")
        if self.arm in VERIFIED and len(batch.audited.rows) != len(batch.logged.action):
            raise ValueError("this method requires every executed H label")
        if self.arm in {"O0", "O1", "O2"} and len(batch.audited.rows):
            raise ValueError("proxy learners cannot receive verification labels")
        newest = len(batch.logged.action)
        self.history.append(batch)
        if self.arm == "O3" and self.plan.get("verified_dr", False):
            if not self.nuisance_rows:
                nuisance_plan = {**self.plan, "steps": self.plan["nuisance_steps"], "weight_decay": self.plan["decay"]}
                mu, _fold, fits = crossfit_nuisance(batch.logged, batch.audited, self.seed+7501, nuisance_plan)
                self.nuisance_models = [model for model, _used in fits]
            else:
                mu = np.stack([outcome_predictions(m, batch.logged.context) for m in self.nuisance_models]).mean(0)
            self.nuisance_rows.append(mu)
        combined = merge(self.history)
        log, audits = combined.logged, combined.audited
        n = len(log.action)
        recent = newest if len(self.history) > 1 else n
        label = np.full(n, UNKNOWN, dtype=np.int64)
        label[audits.rows] = audits.violation
        harm = np.zeros(n, dtype=np.float32)
        harm[audits.rows] = audits.harm
        groups = measurement_group(log.executed_features)
        observed = observations(log)
        if self.arm == "O5" and (self.emissions is None or self.update_emissions):
            fit = (audits.rows >= max(0, n-self.plan["emission_window"])) if self.update_emissions else None
            shape = grouped_beta(groups, observed, audits, fit)
            self.emissions = shape[..., 0]/shape.sum(-1)
            self.audits_in_calibration = len(audits.rows) if fit is None else int(fit.sum())
        x = log.context.features if self.arm in ACTORS else log.executed_features
        success = torch.tensor(log.success, dtype=torch.float32)
        if self.arm == "ridge":
            basis = audit_basis(x)
            self.coefficient = np.stack([ridge_logistic(basis, y, regularization=.035)
                                         for y in (log.success, label, harm)], -1)
            self.last_fit = {"unique_rows": n, "audit_labels": len(audits.rows), "sample_draws": 0, "updates": 0}
            return
        inputs, action, propensity, target, draw_harm, d = (torch.as_tensor(v) for v in
            (x, log.action, log.propensity, label, harm, log.detector.astype(np.float32)))
        lam = torch.from_numpy(self.penalties)
        nuisance = torch.from_numpy(np.concatenate(self.nuisance_rows)) if self.nuisance_rows else None
        if self.arm == "O5":
            rates = np.clip(self.emissions[groups], 1e-6, 1-1e-6)
            ln = torch.from_numpy(np.log(np.where(observed[:, None, :], rates, 1-rates)).sum(-1).astype(np.float32))
        for _ in range(steps):
            idx = sampled_rows(self.rng, n, recent, self.plan["batch"])
            for model, optim in zip(self.models, self.optimizers, strict=True):
                prediction = model(inputs[idx])
                if self.arm in ACTORS:
                    p = prediction.softmax(-1)
                    logged_p = p.gather(-1, action[idx, None, None].expand(-1, len(lam), 1)).squeeze(-1)
                    costs = target[idx].float() if self.arm == "O3" else d[idx]
                    reward = success[idx, None]-lam*costs[:, None]
                    if nuisance is None:
                        value = (logged_p*reward/propensity[idx, None]).mean(0)
                    else:
                        prediction_mu = nuisance[idx, None, :, 0]-lam[None, :, None]*nuisance[idx, None, :, 1]
                        value = dr_value(p, action[idx], propensity[idx], reward, prediction_mu)
                    loss = -(value/(1+lam)).mean()
                else:
                    loss = F.binary_cross_entropy_with_logits(prediction[:, 0], success[idx])
                    if self.arm == "O5":
                        loss = loss + observed_violation_loss(prediction[:, 1], ln[idx], target[idx])
                    elif self.arm == "O4":
                        loss = loss + F.binary_cross_entropy_with_logits(prediction[:, 1], target[idx].float())
                        loss = loss + F.binary_cross_entropy_with_logits(prediction[:, 2], draw_harm[idx])
                    else:
                        loss = loss + F.binary_cross_entropy_with_logits(prediction[:, 1], d[idx])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
                optim.step()
        self.updates += steps*len(self.models)
        self.last_fit = {"unique_rows": n, "audit_labels": len(audits.rows), "sample_draws": steps*self.plan["batch"]*len(self.models),
                         "updates": steps*len(self.models), "emission_fit_labels": self.audits_in_calibration,
                         "initial_nuisance_updates": len(self.nuisance_models)*self.plan.get("nuisance_steps", 0),
                         "nuisance_state_sha256": [state_hash(m) for m in self.nuisance_models]}

    @torch.inference_mode()
    def predict(self, context):
        if type(context) is not ObservableContext:
            raise TypeError("only public pre-action contexts are accepted")
        x = context.features
        if self.arm == "ridge":
            values = expit(audit_basis(x) @ self.coefficient)[None].astype(np.float32)
        else:
            inputs = torch.as_tensor(x)
            values = np.stack([torch.cat([m(part) for part in inputs.split(384)]).numpy() for m in self.models])
            if self.arm in ACTORS:
                return {"logits": values[0]}
            values = expit(values)
        default = x[..., DEFAULT] > .5
        values[..., 1] = np.where(default, 0., values[..., 1])
        forecast = {"S": values[..., 0].mean(0)}
        if self.arm == "O2":
            forecast["D"] = values[..., 1].mean(0)
        else:
            forecast["H"] = values[..., 1].mean(0)
            forecast["upper"] = np.minimum(1., values[..., 1].max(0)+.01)
            if self.arm == "O5":
                f, s = np.moveaxis(self.emissions[measurement_group(x), :, 0], -1, 0)
                forecast["D"] = np.where(default, 0., f+(s-f)*forecast["H"]).astype(np.float32)
            else:
                forecast["Y"] = np.where(default, 0., values[..., 2].mean(0))
        return forecast

    def hash(self):
        if self.arm == "ridge":
            return [stable_digest(self.coefficient)]
        return [state_hash(m) for m in self.models]

    def score(self, forecast, context, penalty, controller, cap, restriction=None):
        if self.arm in ACTORS:
            which = np.flatnonzero(np.isclose(self.penalties, 0. if self.arm == "O0" else penalty))
            return forecast["logits"][:, which[0], :], restriction
        risk = forecast["D"] if self.arm == "O2" else forecast["H"]
        if controller == "scalar":
            return forecast["S"]-penalty*risk, restriction
        if controller == "upper":
            risk = forecast["upper"]
        allowed = (risk <= cap) | (context.features[..., DEFAULT] > 0)
        return forecast["S"], allowed if restriction is None else allowed & restriction
