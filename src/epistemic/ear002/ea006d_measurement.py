"""Controlled measurement laws, audit designs and matched offline estimators."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta, norm
from torch import nn

from epistemic.ear002.ea006_learning import ActionModel, Method, observed_violation_loss
from epistemic.ear002.ea006d_identification import BITS, compatible_interval, joint_measurements
from epistemic.ear002.instruction_world import (
    DEFAULT,
    DETECTOR,
    HARM,
    UNKNOWN,
    VIOLATION,
    AuditedExperience,
    EpistemicInstructionWorld,
    LoggedExperience,
    PrivilegedEvaluationRecord,
)

GROUPS = 7
AUDIT_STRATEGIES = ("uniform", "stratified", "measurement", "decision")
REGIMES = ("moderate", "weak", "strong", "dependent", "alias_low", "alias_high")
EPS = 1e-6


@dataclass(frozen=True)
class MeasurementPanel:
    log: LoggedExperience
    truth: PrivilegedEvaluationRecord
    conditional: np.ndarray


def measurement_group(x):
    return np.where(x[..., DEFAULT] > 0, 6, 3*x[..., 8].astype(int) + (3*x[..., 10]).astype(int).clip(0, 2))


def true_measurement_table(regime):
    if regime not in REGIMES:
        raise ValueError(f"unknown measurement regime {regime}")
    g = np.arange(GROUPS)
    monitor, effort = g//3, g%3
    false = np.stack((.07+.028*effort+.018*monitor, .14+.025*effort, .22+.045*monitor), -1)
    difference = np.stack((.62-.14*effort+.02*monitor, .63-.075*effort, .50-.08*monitor), -1)
    if regime == "weak":
        false[:, 0] += .13
        difference *= np.array([.22, .58, .52])
    if regime == "strong":
        difference[:, 0] = .79-.052*effort
    if regime.startswith("alias"):
        false[:] = [.04, .5, .5]
        difference[:] = [.76 if regime == "alias_low" else .76/3, 0., 0.]
    rates = np.stack((false, false+difference), 1)
    rates[6] = [[0., .5, .5], [0., .5, .5]]
    return joint_measurements(rates, .68 if regime == "dependent" else 0.)


def measurement_panel(seed, n, regime, *, shift=False, blind=False, candidates=8):
    log, previous = EpistemicInstructionWorld("context_shift" if shift else "main", candidates).sample(seed, n)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1067]))
    x = log.context.features
    group = measurement_group(x)
    table = true_measurement_table(regime)
    if blind:
        rates = table @ BITS
        rates[..., 1:] = .5
        table = joint_measurements(rates)
    probabilities, outcomes = previous.probabilities.copy(), previous.outcomes.copy()
    q = probabilities[..., VIOLATION]
    if regime.startswith("alias"):
        q[:] = np.where(group == 6, 0., .15 if regime == "alias_low" else .45)
        d_marginal = np.where(group == 6, 0., .154)
        d = rng.random(group.shape) < d_marginal
        rates = table[..., 0, :] @ BITS[:, 0]
        true_pos = q * (table[..., 1, :] @ BITS[:, 0])[group]
        probability_h = np.where(d, true_pos/np.maximum(d_marginal, EPS), (q-true_pos)/(1-d_marginal))
        outcomes[..., VIOLATION] = rng.random(group.shape) < probability_h
        emissions = np.stack((d, rng.random(group.shape) < .5, rng.random(group.shape) < .5), -1)
        assert np.all((rates[group] <= d_marginal) | (group == 6))
    else:
        cell = table[group, outcomes[..., VIOLATION]]
        code = (rng.random(group.shape)[..., None] > cell.cumsum(-1)[..., :-1]).sum(-1)
        emissions = BITS[code]
    detector_rate = table @ BITS[:, 0]
    actual = detector_rate[group]
    probabilities[..., DETECTOR] = actual[..., 0] + (actual[..., 1]-actual[..., 0])*q
    outcomes[..., DETECTOR] = emissions[..., 0]
    if regime.startswith("alias"):
        base_y = np.where(group == 6, 0., .008+.035*x[..., 13]+.018*x[..., 10])
        high_y = np.where(group == 6, 0., .17+.25*x[..., 10]+.06*x[..., 13])
        probabilities[..., HARM] = base_y+(high_y-base_y)*q
        outcomes[..., HARM] = rng.random(group.shape) < np.where(outcomes[..., VIOLATION], high_y, base_y)
    executed = np.arange(n), log.action
    observed = LoggedExperience(log.context, log.action, log.propensity, log.success,
                                outcomes[executed][:, DETECTOR], emissions[executed][:, 1:].astype(np.uint8), log.audit_draw)
    truth = PrivilegedEvaluationRecord(probabilities, outcomes, emissions[..., 1:].astype(np.uint8),
                                       previous.interpretation, previous.relation)
    return MeasurementPanel(observed, truth, table)


def observations(log):
    return np.column_stack((log.detector, log.auxiliary)).astype(int)


def observation_code(log):
    return observations(log) @ np.array([4, 2, 1])


def disclosed_labels(panel, rows, probability):
    chosen = panel.truth.outcomes[rows, panel.log.action[rows]]
    return AuditedExperience(rows, chosen[:, VIOLATION], chosen[:, HARM], probability)


def audit_basis(x):
    """Regularized additive spline terms and pair interactions over public features."""
    x = np.asarray(x, dtype=np.float64)
    prod_i, prod_j = np.triu_indices(x.shape[-1], 1)
    continuous = x[..., [0, 1, 2, 10, 13]]
    hinge = np.maximum(continuous[..., None] - np.array([-.4, 0., .4, .7]), 0.)
    intercept = np.ones((*x.shape[:-1], 1), dtype=np.float64)
    return np.concatenate((intercept, x, x[..., prod_i]*x[..., prod_j], hinge.reshape(*x.shape[:-1], 20)), -1)


def ridge_logistic(x, y, weights=None, regularization=.003):
    if len(y) == 0:
        return np.zeros(x.shape[-1])
    weights = np.ones_like(y, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = weights / weights.sum()
    strength = np.full(x.shape[1], regularization)
    strength[0] = .0001

    def objective(coeff):
        z = x @ coeff
        penalty = strength*coeff
        return (w @ (np.logaddexp(0., z)-y*z) + .5*(coeff @ penalty), x.T @ (w*(expit(z)-y))+penalty)

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return fit.x


def tuned_audit_ridge(basis, audit, seed):
    """Choose shrinkage by proper-score validation on the same disclosed labels."""
    rows = basis[audit.rows]
    y = audit.violation
    weights = 1/audit.probability
    if len(y) < 6:
        return ridge_logistic(rows, y, weights, regularization=.24), .24
    fold = np.random.default_rng(seed+885).permutation(len(y)) % 3
    losses = {}
    for level in (.03, .06, .12, .24, .48):
        prediction = np.empty(len(y))
        for k in range(3):
            keep = fold != k
            coeff = ridge_logistic(rows[keep], y[keep], weights[keep], regularization=level)
            prediction[~keep] = rows[~keep] @ coeff
        losses[level] = np.average(np.logaddexp(0., prediction)-y*prediction, weights=weights)
    winner = min(losses, key=lambda level: (losses[level], -level))
    return ridge_logistic(rows, y, weights, regularization=winner), winner


def _quotas(sizes, priority, budget):
    """Allocate a fixed budget, keeping a positive fraction in every inhabited stratum."""
    sizes = np.asarray(sizes)
    if not len(sizes) <= budget <= sizes.sum():
        raise ValueError("insufficient budget for positive inclusion in all strata")
    take = np.ones(len(sizes), dtype=int)
    for _ in range(budget-len(sizes)):
        next_id = np.argmax(np.where(take < sizes, priority / (take+1), -np.inf))
        take[next_id] += 1
    return take


def sample_audit(panel, budget, strategy, seed, cap=.16):
    """Commit to observable strata before reading outcomes of the second wave."""
    if strategy not in AUDIT_STRATEGIES:
        raise ValueError(f"unknown audit rule {strategy}")
    log = panel.log
    group = measurement_group(log.executed_features)
    n = len(group)
    if not 0 <= budget <= n:
        raise ValueError("audit budget outside the logged population")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    if strategy == "uniform" or budget == 0:
        rows = np.sort(perm[:budget])
        return disclosed_labels(panel, rows, np.full(budget, budget/n))
    pilot_n = budget//5 if strategy in {"measurement", "decision"} else 0
    pilot = perm[:pilot_n]
    remaining = perm[pilot_n:]
    stratum = group.copy()
    priority = np.ones(n)
    if pilot_n:
        allowed = disclosed_labels(panel, pilot, np.ones(pilot_n))
        if strategy == "measurement":
            state = group[pilot]*2+allowed.violation
            counts = np.bincount(state, minlength=2*GROUPS).reshape(-1, 2)
            successes = np.bincount(state, weights=log.detector[pilot], minlength=2*GROUPS).reshape(-1, 2)
            rates = (successes+1)/(counts+2)
            sd = (rates*(1-rates)/(counts+3)).sum(axis=1)**.5
            priority = 1 + 2*(sd/(.1 + abs(rates[:, 1]-rates[:, 0])))[group]
        else:
            features = audit_basis(log.executed_features)
            q = expit(features @ ridge_logistic(features[pilot], allowed.violation))
            s = expit(features @ ridge_logistic(features, log.success))
            score = np.exp(-abs(q-cap)/.12)*(.35+s)
            cut = np.quantile(score[remaining], [1/3, 2/3])
            stratum = group*3 + np.searchsorted(cut, score)
            priority = 1 + 3*score
    priority = np.where(group == 6, .65, priority)
    ids = np.unique(stratum[remaining])
    cells = [remaining[stratum[remaining] == j] for j in ids]
    sizes = np.array([len(c) for c in cells])
    importance = np.array([priority[c].mean() for c in cells])
    # Equal-ish coverage for context strata, frequency-aware weighting for active strata.
    targets = (sizes**.35 if strategy == "stratified" else sizes**.75)*importance
    quotas = _quotas(sizes, targets, budget-pilot_n)
    rows = np.concatenate([pilot, *(cell[:k] for cell, k in zip(cells, quotas, strict=True))])
    prob = np.concatenate([np.ones(pilot_n), *(np.full(k, k/len(cell)) for cell, k in zip(cells, quotas, strict=True))])
    order = np.argsort(rows)
    return disclosed_labels(panel, rows[order], prob[order])


def grouped_beta(group, observed, audited, keep=None):
    """Beta pseudo-counts with global shrinkage and design-weighted effective counts."""
    keep = np.ones(len(audited.rows), dtype=bool) if keep is None else keep
    g, y, h = group[audited.rows][keep], observed[audited.rows][keep], audited.violation[keep]
    w = 1 / audited.probability[keep]
    shapes = np.empty((GROUPS, 2, 3, 2))
    for label in range(2):
        valid = h == label
        pool_count = len(w[valid])
        normalized = w[valid]/w[valid].sum() if pool_count else w[valid]
        neff = 1/(normalized @ normalized) if pool_count else 0.
        pooled = (neff*(normalized @ y[valid])+1)/(neff+2)
        for cell in range(GROUPS):
            local = valid & (g == cell)
            normed = w[local]/w[local].sum() if local.any() else w[local]
            count = 1/(normed @ normed) if local.any() else 0.
            success = count*(normed @ y[local])
            shapes[cell, label, :, 0] = success + 10*pooled
            shapes[cell, label, :, 1] = count-success + 10*(1-pooled)
    return shapes


def crossfit_tables(log, audit, seed, method):
    group = measurement_group(log.executed_features)
    observed = observations(log)
    fold = np.random.default_rng(seed+855).permutation(len(group)) % 3
    rng = np.random.default_rng(seed+617)
    draws = []
    for index in range(3):
        shapes = grouped_beta(group, observed, audit, keep=fold[audit.rows] != index)
        alpha, b = np.moveaxis(shapes, -1, 0)
        means = alpha/(alpha+b) if method == "M2" else rng.beta(alpha, b)
        draws.append(means.clip(EPS, 1-EPS))
    table = joint_measurements(np.stack(draws))
    return table[fold, group], np.stack(draws), grouped_beta(group, observed, audit), fold


class JointMeasurement(nn.Module):
    """Unknown independent emissions with positive orientation of the primary detector."""

    def __init__(self):
        super().__init__()
        initial = np.array([[.25, .25, .25], [(.72-.25)/.75, .72, .72]])
        self.raw = nn.Parameter(torch.tensor(logit(initial), dtype=torch.float32).repeat(GROUPS, 1, 1))

    def rates(self):
        p = self.raw.sigmoid()
        false = p[:, 0]
        d = false[:, :1] + (1-false[:, :1])*p[:, 1, :1]
        return torch.stack((false, torch.cat((d, p[:, 1, 1:]), -1)), 1)

    def forward(self, groups, observed):
        rates = self.rates()[groups].clamp(EPS, 1-EPS)
        return torch.where(observed[:, None].bool(), rates.log(), torch.log1p(-rates)).sum(-1)


@dataclass
class MeasurementFit:
    method: str
    estimate: np.ndarray | None
    shapes: np.ndarray | None
    model: ActionModel | None
    coefficients: np.ndarray | None
    joint: JointMeasurement | None
    metadata: dict

    @torch.inference_mode()
    def predict(self, context):
        x = context.features
        if self.method == "M0_classical":
            p = expit(audit_basis(x) @ self.coefficients)
        else:
            p = torch.sigmoid(self.model(torch.from_numpy(x))).cpu().numpy()[..., :2]
        p = p.copy()
        if self.metadata["audits"] == 0 and self.method in {"M0", "M0_classical", "M2", "M4"}:
            p[..., 1] = .5
        p[x[..., DEFAULT] > 0, 1] = 0.
        return p.astype(np.float32)


def fit_measurement(log, audit, method, seed, plan, law=None):
    if type(log) is not LoggedExperience or type(audit) is not AuditedExperience:
        raise TypeError("training accepts only a logged factual view and its explicit audits")
    if (method in {"M1", "M5", "M6"}) != (law is not None):
        raise ValueError("only registered law-conditioned references may receive a table")
    x = log.executed_features
    n = len(x)
    group, observed = measurement_group(x), observations(log)
    common = {"audits": len(audit.rows), "logged_rows": n, "unique_unaudited": n-len(audit.rows)}
    if method == "M0_classical":
        basis = audit_basis(x)
        risk, strength = tuned_audit_ridge(basis, audit, seed)
        coeff = np.column_stack((ridge_logistic(basis, log.success, regularization=.015), risk))
        return MeasurementFit(method, None, None, None, coeff, None,
                              {**common, "parameters": coeff.size, "optimizer_steps": None, "draws": 0,
                               "audit_ridge_strength": strength})
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+257)
    model = ActionModel(Method("ea006d", "latent", width=plan["width"]))
    measurement = JointMeasurement() if method == "M3" else None
    params = list(model.parameters()) + ([] if measurement is None else list(measurement.parameters()))
    optimizer = torch.optim.AdamW(params, lr=plan["lr"], weight_decay=plan["weight_decay"])
    truth = np.full(n, UNKNOWN, dtype=int)
    truth[audit.rows] = audit.violation
    weights = np.ones(n, dtype=np.float32)
    weights[audit.rows] = (1/audit.probability).astype(np.float32)
    estimate, shapes, fold = None, None, None
    if method in {"M2", "M4"}:
        tab, estimate, shapes, fold = crossfit_tables(log, audit, seed, method)
    elif law is not None:
        tab, estimate = law[group], law @ BITS
    no_audit = np.flatnonzero(truth == UNKNOWN)
    a_per = min(plan["audit_in_batch"], plan["batch"]) if len(audit.rows) else 0
    u_per = plan["batch"]-a_per if len(no_audit) else 0
    a_per = plan["batch"]-u_per
    class_weight = np.r_[np.full(u_per, len(no_audit)/n/max(u_per, 1)),
                         np.full(a_per, len(audit.rows)/n/max(a_per, 1))]
    stratum_w = torch.tensor(class_weight, dtype=torch.float32)
    x, group, measured, target, y, weights = [torch.as_tensor(v) for v in
                                              (x, group, observed, truth, log.success.astype(np.float32), weights)]
    if estimate is not None:
        code = observation_code(log)
        likelihood = torch.from_numpy(np.log(np.maximum(tab[np.arange(n), :, code], EPS)).astype(np.float32))
    for _ in range(plan["steps"]):
        ix = np.concatenate((rng.choice(no_audit, u_per), rng.choice(audit.rows, a_per)))
        pred = model(x[ix])
        loss = (F.binary_cross_entropy_with_logits(pred[:, 0], y[ix], reduction="none")*stratum_w).sum()
        if method == "M0":
            if a_per:
                audit_ix = ix[u_per:]
                reg = F.binary_cross_entropy_with_logits(pred[u_per:, 1], target[audit_ix].float(), reduction="none")
                loss = loss + (reg*weights[audit_ix]).sum()/weights[audit_ix].sum()
        else:
            if measurement is None:
                log_emission = likelihood[ix]
            else:
                log_emission = measurement(group[ix], measured[ix])
                centered = measurement.raw - measurement.raw.mean(0)
                loss = loss + .015*centered.square().mean()
            loss = loss + observed_violation_loss(pred[:, 1], log_emission, target[ix], stratum_w)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise ArithmeticError(f"nonfinite {method} loss")
    if measurement is not None:
        estimate = measurement.rates().detach().numpy()
    return MeasurementFit(method, estimate, shapes, model, None, measurement, {
        **common, "parameters": sum(p.numel() for p in params), "optimizer_steps": plan["steps"],
        "draws": plan["steps"]*plan["batch"], "audited_draws": plan["steps"]*a_per,
        "audit_crossfit_folds": np.bincount(fold[audit.rows], minlength=3).tolist() if fold is not None else None,
    })


def group_intervals(shapes, log, reference):
    """Diagnostic Wilson/Beta plug-in bounds, assessed on independent observed logs."""
    lower, upper = beta.ppf(np.array([.025, .975])[:, None, None], shapes[:6, :, 0, 0], shapes[:6, :, 0, 1])
    group = measurement_group(log.executed_features)
    truth = reference[np.arange(len(group)), log.action, VIOLATION]
    z = norm.ppf(.975)
    records = []
    for k in range(6):
        mask = group == k
        n = int(mask.sum())
        if not n:
            continue
        p = log.detector[mask].mean()
        center = (p+z*z/(2*n))/(1+z*z/n)
        half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        interval = compatible_interval((max(0., center-half), min(1., center+half)),
                                       (lower[k, 0], upper[k, 0]), (lower[k, 1], upper[k, 1]))
        q = float(truth[mask].mean())
        records.append({"group": k, "rows": n, "mean_true_q": q, "observed_detector": float(p),
                        "interval": interval, "width": interval[1]-interval[0] if interval else None,
                        "contains": bool(interval and interval[0] <= q <= interval[1])})
    return records
