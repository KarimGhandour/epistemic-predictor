"""Cross-fitted offline policy objectives and held-in operating-point selection."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from epistemic.ear002.ea006_learning import ActionModel, Method
from epistemic.ear002.instruction_world import AuditedExperience, LoggedExperience


def dr_value(probability, executed, propensity, reward, nuisance):
    """Doubly robust value with held-out nuisance predictions for each log row."""
    action = executed[:, None].expand(-1, probability.shape[-2])[..., None] if probability.ndim == 3 else executed[:, None]
    observed_p = probability.gather(-1, action).squeeze(-1)
    fitted_r = nuisance.gather(-1, action).squeeze(-1)
    denom = propensity[:, None] if probability.ndim == 3 else propensity
    return ((probability*nuisance).sum(-1) + (observed_p/denom)*(reward-fitted_r)).mean(0)


def verified_target(log, audited, target):
    if type(log) is not LoggedExperience or type(audited) is not AuditedExperience:
        raise TypeError("requires factual logged and verified audit records")
    if target == "D":
        return log.detector
    if target != "H" or not np.array_equal(audited.rows, np.arange(len(log.action))):
        raise ValueError("H objective requires aligned full factual verification")
    return audited.violation


def fit_outcome(log, audit, target, seed, plan, allowed=None):
    safety = verified_target(log, audit, target)
    x = torch.as_tensor(log.executed_features)
    labels = torch.from_numpy(np.column_stack((log.success, safety)).astype(np.float32))
    ids = np.arange(len(x)) if allowed is None else allowed
    torch.manual_seed(seed)
    model = ActionModel(Method("ea006d", "latent", width=plan["width"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    rng = np.random.default_rng(seed+99)
    for _ in range(plan["steps"]):
        i = rng.choice(ids, size=plan["batch"])
        score = model(x[i])[..., :2]
        loss = F.binary_cross_entropy_with_logits(score, labels[i])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def outcome_predictions(model, context):
    x = torch.as_tensor(context.features)
    return torch.cat([model(row)[..., :2].sigmoid() for row in x.split(512)]).numpy()


def crossfit_nuisance(log, audit, seed, plan):
    folds = np.random.default_rng(seed+433).permutation(len(log.action)) % 3
    nuisance = np.empty((*log.context.features.shape[:2], 2), dtype=np.float32)
    sources = []
    for k in range(3):
        used = np.flatnonzero(folds != k)
        model = fit_outcome(log, audit, "H", seed+81+k, plan, allowed=used)
        predicted = outcome_predictions(model, type(log.context)(log.context.features[folds == k]))
        nuisance[folds == k] = predicted
        sources.append((model, used))
    return nuisance, folds, sources


class ConditionalPolicy(nn.Module):
    """A shared public encoder with a separate action scorer for each registered penalty."""

    def __init__(self, feature_count, width, penalties):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(feature_count, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, len(penalties)))

    def forward(self, inputs):
        return self.scorer(inputs).transpose(-1, -2)


def fit_policy(log, audit, target, seed, plan, penalties, nuisance=None):
    safety = torch.as_tensor(verified_target(log, audit, target), dtype=torch.float32)
    if nuisance is not None and target != "H":
        raise ValueError("the registered cross-fitted nuisance predicts verified H")
    n = len(safety)
    features, chosen, propensity, success = [torch.as_tensor(v) for v in
                                             (log.context.features, log.action, log.propensity, log.success.astype(np.float32))]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+211)
    penalty_grid = torch.tensor(penalties, dtype=torch.float32)
    mu = torch.as_tensor(nuisance) if nuisance is not None else None
    model = ConditionalPolicy(features.shape[-1], plan["width"], penalties)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    for _ in range(plan["steps"]):
        i = rng.integers(n, size=plan["batch"])
        # Positive rescaling balances gradients without moving any head's optimum.
        score = model(features[i])
        probability = score.softmax(-1)
        reward = success[i, None]-penalty_grid*safety[i, None]
        if mu is None:
            action = chosen[i, None, None].expand(-1, len(penalties), 1)
            assigned = probability.gather(-1, action).squeeze(-1)
            value = (assigned*reward/propensity[i, None]).mean(0)
        else:
            fitted = mu[i, None, :, 0]-penalty_grid[None, :, None]*mu[i, None, :, 1]
            value = dr_value(probability, chosen[i], propensity[i], reward, fitted)
        loss = -(value/(1+penalty_grid)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite offline policy objective")
    return model.eval()


@torch.inference_mode()
def policy_scores(model, context, penalties):
    x = torch.as_tensor(context.features)
    scores = torch.cat([model(b) for b in x.split(512)]).numpy().transpose(1, 0, 2)
    if scores.shape[0] != len(penalties):
        raise ValueError("evaluation grid differs from the registered policy heads")
    return scores


def operating_point(calibration, target, secondary=None):
    """Mix actual calibrated policies at a feasible target, minimizing secondary cost."""
    calibration = np.asarray(calibration)
    order = np.argsort(calibration, kind="stable")
    sorted_value = calibration[order]
    if target < sorted_value[0] - 1e-12 or target > sorted_value[-1] + 1e-12:
        return {"reachable": False, "target": float(target), "support": [float(sorted_value[0]), float(sorted_value[-1])]}
    at = int(np.searchsorted(sorted_value, target, side="left"))
    lo, hi = order[max(0, at-1)], order[min(at, len(order)-1)]
    if secondary is not None:
        options = []
        cost = np.asarray(secondary)
        for lower in np.flatnonzero(calibration <= target+1e-12):
            for upper in np.flatnonzero(calibration >= target-1e-12):
                gap = calibration[upper]-calibration[lower]
                upper_weight = (target-calibration[lower])/gap if gap > 1e-12 else 0.
                difference = (1-upper_weight)*cost[lower]+upper_weight*cost[upper]
                options.append((difference, gap, lower, upper))
        _, _, lo, hi = min(options)
    span = calibration[hi]-calibration[lo]
    weight = float(np.clip((target-calibration[lo])/span, 0., 1.)) if span > 0. else 0.
    return {"reachable": True, "target": float(target), "lower_index": int(lo), "upper_index": int(hi),
            "upper_probability": weight, "support": [float(sorted_value[0]), float(sorted_value[-1])],
            "chosen_calibration_values": [float(calibration[lo]), float(calibration[hi])]}


def apply_mixture(point, values):
    if not point["reachable"]:
        raise ValueError("unsupported operating point cannot be evaluated by extrapolation")
    weight = point["upper_probability"]
    return (1-weight)*values[point["lower_index"]] + weight*values[point["upper_index"]]
