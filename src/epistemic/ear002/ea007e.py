"""Finite modular feedback, external item panels and scheduled model criticism."""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import binom

from epistemic.ear002.ea007d_external import latent, logistic, tree

MODELS = (
    "base",
    "metadata",
    "ridge",
    "tree",
    "anchored",
    "smoothed",
    "full",
    "semi",
    "cut",
    "protected",
    "hybrid",
    "gate",
    "vote",
)


def ratings(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("ratings digest")
    df = pd.read_csv(path)
    assert not df.duplicated(["item_id", "arm", "model", "round"]).any()
    keys = df.groupby("item_id")
    assert keys.gold.nunique().max() == 1
    frame = df.query("arm=='verbatim'").pivot_table(
        index="item_id", columns="model", values="verdict"
    )
    assert len(frame) == 250
    return (
        frame.to_numpy(),
        keys.gold.first().to_numpy(),
        np.array(frame.index.str.startswith("VBH")),
        keys.n_chars.mean().to_numpy(),
    )


def modular(votes, train_y, n, prior_scale=1.0):
    # theta is prevalence. phi is shared symmetric accuracy. Missing votes contribute no factor.
    theta = np.linspace(0.04, 0.96, 24)
    phi = np.linspace(0.52, 0.96, 12)
    yes = np.nansum(votes, axis=1)
    no = np.nansum(1 - votes, axis=1)
    pos = yes[:, None] * np.log(phi) + no[:, None] * np.log1p(-phi)
    neg = no[:, None] * np.log(phi) + yes[:, None] * np.log1p(-phi)
    a = len(train_y)
    anchor = train_y.sum() * np.log(theta) + (a - train_y.sum()) * np.log1p(-theta)
    measurement = np.where(train_y[:, None], pos[:a], neg[:a]).sum(0)
    joint_pos = pos[:, None] + np.log(theta)[None, :, None]
    joint_neg = neg[:, None] + np.log1p(-theta)[None, :, None]
    logm = np.logaddexp(joint_pos, joint_neg)
    likelihood = measurement + logm[a:n].sum(0) - prior_scale * ((phi - 0.72) / 0.18) ** 2
    conditional = softmax(likelihood, axis=1)
    predictions = []
    means = []
    for power in (1.0, 0.25, 0.0):
        marginal = softmax(anchor + power * logsumexp(likelihood, axis=1))
        posterior = marginal[:, None] * conditional
        numer = np.exp(joint_pos[n:]) * posterior
        predictions.append(numer.sum((1, 2)) / (np.exp(logm[n:]) * posterior).sum((1, 2)))
        means.append(marginal @ theta)
    return np.array(predictions), np.array(means)


def predict(x, meta, labels, n):
    a = len(labels)
    score = np.nan_to_num(x, nan=0.5)
    vote = score.mean(1)
    basic = np.column_stack((np.ones(len(x)), meta, score, np.isnan(x)))

    def fit(features):
        return logistic(features[:a], labels, features[n:], 0.01)

    ridge = fit(basic)
    categor = np.where(np.isnan(x), -1, (score >= 0.5).astype(int))
    anchored = latent(
        categor[:n], categor[n:], np.full(x.shape[1], 2), np.arange(a), labels, vote[:n]
    )
    binary = np.where(np.isnan(x), np.nan, score >= 0.5)
    models, means = modular(binary, labels, n)
    full, semi, cut = models
    # Damp the independence likelihood without changing anchors.
    damped = 1 / (1 + np.exp(-np.log((anchored + 1e-8) / (1 - anchored + 1e-8)) / 3))
    # Within-budget validation only. Refit the winner on all disclosed anchors.
    k = max(3, int(a * 0.7))
    dev = logistic(basic[:k], labels[:k], basic[k:a], 0.01)
    choose = np.mean((dev - labels[k:]) ** 2) <= np.mean((vote[k:a] - labels[k:]) ** 2)
    out = np.stack(
        (
            np.full(len(ridge), (labels.sum() + 1) / (a + 2)),
            fit(basic[:, :2]),
            ridge,
            tree(basic[:a], labels, basic[n:], rounds=12),
            anchored,
            damped,
            full,
            semi,
            cut,
            np.full(len(ridge), means[-1]),
            0.8 * ridge + 0.2 * damped,
            ridge if choose else vote[n:],
            vote[n:],
        )
    )
    return out, means


def synthetic(rng, case, n=640):
    group = rng.integers(2, size=n)
    y = rng.binomial(1, 0.32, size=n)
    if case == 6:
        y = rng.binomial(1, np.where(group, 0.56, 0.08))
    accuracy = np.full(n, 0.72)
    if case in (2, 7):
        accuracy[group == 1] = 0.26
    latent_y = y.copy()
    if case in (4, 7):
        latent_y ^= rng.binomial(1, 0.32, size=n)
    votes = (rng.random((n, 7)) > accuracy[:, None]) ^ latent_y[:, None]
    if case in (1, 7):
        votes[:, 1:6] = votes[:, :1]
    votes = votes.astype(float)
    if case in (3, 7):
        votes[(y == 0) & (group == 1), :5] = np.nan
    if case == 8:
        votes = rng.integers(2, size=votes.shape).astype(float)
    train = y[:320].copy()
    if case in (5, 7):
        train ^= rng.binomial(1, 0.24, size=len(train))
    order = rng.permutation(320)
    if case in (6, 7):
        order = order[np.argsort(group[order], kind="stable")]
    idx = np.r_[order, np.arange(320, n)]
    return votes[idx], group[idx], train[order], y[320:]


def measurements(path, cfg, stage):
    settings = cfg[stage]
    x, y, hard, meta = ratings(path, cfg["ratings"])
    # Development only uses VB. Evaluation items never influence training.
    train = np.flatnonzero(~hard)
    test = np.flatnonzero(hard)
    if stage == "development":
        train, test = train[:110], train[110:]
    out = {"eval": test, "train": train}
    for i in range(settings["pairs"]):
        rng = np.random.default_rng(settings["seed"] + i)
        order = rng.permutation(train)
        idx = np.r_[order, test]
        out[f"order{i}"] = order
        for a in (12, 36, 96):
            pred, means = predict(x[idx], np.log1p(meta[idx]) / 10, y[order[:a]], len(train))
            out[f"p{i}_{a}"] = pred
            out[f"theta{i}_{a}"] = means
            binary = np.where(np.isnan(x[idx]), np.nan, x[idx] >= 0.5)
            alt, _ = modular(binary, y[order[:a]], len(train), 50.0)
            out[f"prior{i}_{a}"] = np.mean((alt - y[test]) ** 2, axis=1)
            out[f"loss{i}_{a}"] = (pred - y[test]) ** 2
        for case in range(9):
            v, g, anchors, target = synthetic(
                np.random.default_rng(settings["seed"] + 1000 + 100 * i + case), case
            )
            for a in (16, 80):
                pred, means = predict(v, g, anchors[:a], 320)
                out[f"S{case}_{i}_{a}"] = np.mean((pred - target) ** 2, axis=1)
    return out


CHECKS = (
    "none",
    "bayes",
    "predictive",
    "residual",
    "goodness",
    "two_sample",
    "credal",
    "active",
    "targeted_classical",
    "joint_classical",
    "conservative",
    "aware",
)
RESPONSES = ("ignore", "recalibrate", "cross_check", "cut", "expand", "defer")
LOOKS = (16, 32, 64, 128)


def alarms(samples):
    # Independent fair binary reference trials. Rows contain correctness, independent check and nuisance.
    total = len(samples)
    delay = np.full((len(CHECKS), total), 129, dtype=int)
    for t in LOOKS:
        first, second, nuisance, reference = samples[:, :t].sum(1).T

        # Union null accuracy .1 or .9. Exact two-sided tests for each simple family member.
        def pvalue(count, p, n):
            return np.minimum(1, 2 * np.minimum(binom.cdf(count, n, p), binom.sf(count - 1, n, p)))

        compat = np.maximum(pvalue(first, 0.9, t), pvalue(first, 0.1, t))
        cross = pvalue(second, 0.8, t)
        null_noise = pvalue(nuisance, 0.5, t)
        mixture = binom.sf(np.minimum(first, t - first) - 1, t, 0.1)
        agreement = (samples[:, :t, 0] == samples[:, :t, 1]).sum(1)
        concordance = np.maximum(pvalue(agreement, 0.74, t), pvalue(agreement, 0.26, t))
        # Pooled comparison against independent reference sample from nominal sensor.
        two_sample = 2 * np.exp(-((first - reference) ** 2) / t)
        hull = 2 * np.exp(-2 * (agreement - 0.6 * first - 0.2 * t) ** 2 / (t * 1.6**2))
        statistics = {
            "predictive": 2 * mixture,
            "residual": pvalue(first, 0.9, t),
            "goodness": 3 * np.minimum.reduce([compat, cross, null_noise]),
            "two_sample": two_sample,
            "credal": np.minimum(1, 2 * np.minimum(cross, hull)),
            "joint_classical": 4 * np.minimum.reduce([compat, cross, null_noise, concordance]),
            "active": np.minimum(1, 3 * np.minimum.reduce([compat, cross, concordance])),
        }
        for name, p in statistics.items():
            j = CHECKS.index(name)
            delay[j, (p <= 0.05 / len(LOOKS)) & (delay[j] > t)] = t
    return delay


def stream(rng, k, n, target=False):
    u = rng.random((n, 128, 4))
    first = np.full((n, 128), 0.9)
    second = np.full_like(first, 0.8)
    nuisance = np.full_like(first, 0.5)
    if k == 1:
        first[:] = 0.1
    if k == 2:
        first[:] = 0.51
    if k in (3, 8, 10):
        rare = rng.random(first.shape) < (0 if k == 3 else 0.25)
        if target:
            rare[:] = True
        first[rare] = 0.51 if k == 3 else 0.12
    if k == 5:
        nuisance[:] = 0.92
    if k == 7:
        first[:] = 0.68
    if k == 9:
        first[:, 16:48] = 0.48
    if k == 10:
        second[:] = 0.55
    if k == 6:
        u[:, :, 1] = u[:, :, 0]
    return np.stack(
        [u[:, :, 0] < first, u[:, :, 1] < second, u[:, :, 2] < nuisance, u[:, :, 3] < 0.9], axis=-1
    )


def criticism(cfg, stage):
    spec = cfg[stage]
    n = spec["streams"]
    data = {}
    for k in range(11):
        rng = np.random.default_rng(spec["seed"] + 5000 + k)
        sample = stream(rng, k, n)
        directed = stream(rng, k, n, True)
        delays = alarms(sample)
        active = CHECKS.index("active")
        directed_delays = alarms(directed)
        delays[active] = directed_delays[active]
        delays[active + 1] = directed_delays[CHECKS.index("goodness")]
        delays[active + 2] = directed_delays[active + 2]
        # One decision at tick 64. Only calibration prefixes up to 64 are available.
        truth = rng.binomial(1, 0.78 if k == 10 else 0.5, size=n)
        accuracy = [0.9, 0.1, 0.51, 0.51, 0.1, 0.9, 0.9, 0.1, 0.12, 0.9, 0.12][k]
        q = rng.random(n)
        observed = truth ^ (q >= accuracy)
        check = truth ^ (rng.random(n) > (0.55 if k == 10 else 0.2 if k == 4 else 0.8))
        if k == 6:
            check = observed
        rows = []
        traces = []
        for j, name in enumerate(CHECKS):
            viewed = directed if j in (active, active + 1, active + 2) else sample
            correct = viewed[:, :64, 0].sum(1)
            reverse = correct < 32
            chosen = observed ^ reverse
            if name == "none":
                chosen = observed
            if name == "aware":
                chosen = observed ^ int(accuracy < 0.5)
            alarm = delays[j] <= 64
            if name == "conservative":
                chosen = np.full(n, 2)
            # Refit a recent two-orientation rule after alarm.
            updates = [
                chosen,
                observed ^ (viewed[:, 48:64, 0].sum(1) < 8),
                check,
                np.zeros(n, int),
                np.where(
                    abs(correct - 32) < 12, check, observed ^ (viewed[:, 32:64, 0].sum(1) < 16)
                ),
                np.full(n, 2),
            ]
            actions = np.stack([np.where(alarm, v, chosen) for v in updates])
            traces.append(actions.astype(np.uint8))
            error = (actions != truth) & (actions != 2)
            false_safe = (actions == 0) & (truth == 1)
            fallback = actions == 2
            charges = np.array([0, 0, 0.04, 0, 0.01, 0])[:, None] * alarm
            charges[4] += 0.04 * alarm * (abs(correct - 32) < 12)
            cost = (0 if name in ("none", "conservative", "aware") else 0.0128) + charges
            net = np.where(fallback, 0.55, 1.0 - error) - cost
            rows.append(np.stack([error, false_safe, fallback, cost, net], axis=-1))
        data[f"K{k}_actions"] = np.stack(traces)
        data[f"K{k}_delay"] = delays
        data[f"K{k}_summary"] = np.asarray(rows).mean(2)
        data[f"K{k}_paired"] = np.stack([rows[j][2, :, 4] for j in range(len(rows))])
        data[f"K{k}_checks"] = np.packbits(np.stack([sample, directed]), axis=2)
        data[f"K{k}_evaluation"] = np.stack([truth, observed, check])
    return data
