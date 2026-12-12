"""Post-lock diagnostics. Reuse paired seeds only."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from epistemic.ear002.ea007d_operational import update
from experiments.ear002.lh2 import OPTIONS, d, factorial, mix, rng, run, sample


def online(s):
    log, t = d.public_panel(s, 2400, "main")
    model = d.fit_transfer(log, d.audited_view(log, t, 0.35), d.readings(t, s + 1))
    w = d.prior_weights(rng(s + 2).binomial(12, 0.88), 12)
    pkt = d.prepare(*d.public_panel(s + 3, 2400, "main"), model, s + 4, "main")
    cal = d.grid_means(d.estimate_grid(pkt, w, OPTIONS, rng(s + 5)), pkt, OPTIONS, True)
    rows = []
    for reg in ["sensor", "excluded", "alert"]:
        obs = list(
            d.prepare(
                *d.public_panel(s + 6, 4096, "main"),
                model,
                s + 7,
                "excluded" if reg == "alert" else reg,
            )
        )
        if reg == "alert":
            obs[3] = (rng(s + 26).random(4096) < 0.18).astype(int)
        # separate fresh standards, no task outcomes
        updated = w.copy()
        for z in rng(s + 40).random(24) < (0.88 if reg == "excluded" else 0.18):
            updated = update(updated, z)
        means = d.grid_means(d.estimate_grid(obs, updated, OPTIONS, rng(s + 8)), obs, OPTIONS)
        v = mix(means, cal)[8]
        v[4] -= 0.24 / 4096
        rows.append(v)
    return dict(checks=rows)


def reset(s):
    tr = sample(s, 1, 2048)
    test = sample(s + 1, 1, 2048)
    c, y, j = tr
    g, h, k = test
    ids = c * 12 + j

    def joint(ix, p):
        return np.stack(
            [np.bincount(ids[ix], weights=w, minlength=48).reshape(4, 12) for w in [1 - p, p]], 1
        )

    gold = joint(slice(512), y[:512]) + 0.125
    fit = gold
    for _ in range(20):
        vec = np.arange(12)
        prior = fit.sum(2)
        post = prior[c[512:]].copy()
        for votes in [vec % 2, vec // 2 % 2, vec // 4]:
            post *= ((fit @ (votes[:, None] == votes).astype(float)) / prior[:, :, None])[
                c[512:], :, j[512:]
            ]
        fit = gold + joint(slice(512, None), post[:, 1] / post.sum(1))
    rows = []
    for a in [gold, fit]:
        for b in [gold, fit]:
            weights = (a.sum(2)[:, :, None] * b / b.sum(2, keepdims=True))[g, :, k]
            p = weights[:, 1] / weights.sum(1)
            rows.append(((p - h) ** 2).mean())
    z = factorial(tr, test, 512)
    assert np.allclose(rows[3], ((z[4] - h) ** 2).mean())
    val = tuple(x[384:512] for x in tr)
    logits = logit(factorial(tr, val, 384)[5])
    tau = minimize_scalar(
        lambda w: np.logaddexp(0, w * logits * (1 - 2 * val[1])).mean(),
        bounds=(0, 3),
        method="bounded",
    ).x
    z = np.vstack([z, expit(tau * logit(z[5]))])
    from scipy.optimize import minimize

    slope = [
        minimize(
            lambda w, p=p: np.logaddexp(0, (w[0] + w[1] * logit(p)) * (1 - 2 * h)).mean(),
            [0.0, 1.0],
        ).x[1]
        for p in z
    ]
    return dict(
        resets=rows,
        slope=slope,
        bias=[(z[:, g == i] - h[g == i]).mean(1) for i in range(4)],
        loss=((z - h) ** 2).mean(1),
    )


if __name__ == "__main__":
    for f, b, n in [(reset, 13000000, 48), (online, 13100000, 12)]:
        run(f, b, n, "results/OPEN-WORLD-001/diagnostics")
