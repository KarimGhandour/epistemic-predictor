"""Exact controls and sensitivity analyses. No prospective observations."""

import numpy as np
from scipy.special import expit, logit

from epistemic.guardrails.bandit import ExactBanditBelief, NonIidConservativeGuardrail
from epistemic.oversight import power
from epistemic.oversight.laws import Mechanism, expand, kernel, paths, probabilities
from epistemic.oversight.processes import composite, diagnose, inverse_mass, stopped

from .evidence import ROOT, dump, receipt
from .history import population


def independent(dist, steps):
    return np.prod(np.array(dist)[np.indices((len(dist),) * steps).reshape(steps, -1)], axis=0)


def bandit():
    b = ExactBanditBelief(10)
    out = []
    for a in (0.05, 0.01, 0.99 * 0.05 / 1024):
        idx = NonIidConservativeGuardrail(a).plausible_indices(b)
        out.append(
            dict(
                n=len(idx),
                alpha=a,
                exclusion=1 - len(idx) / 1024,
                at_least_one_of_first_two=int((b.hypotheses[idx, :2].sum(1) > 0).sum()),
            )
        )
    # A fixed arm (x=1), two states, independent Normal rewards. The historical
    # implementation is checked after every look against the scalar log LR.
    b = ExactBanditBelief(1)
    deviations = []
    log_lr = 0.0
    for reward in (0.2, 0.7, 1.2, -0.9, 2.0, 0.1):
        log_lr += reward - 0.5
        b.update(np.ones(1), reward)
        deviations.append(abs(b.posterior_probs()[1] - expit(log_lr)))
    return dict(exclusions=out, gaussian_scalar_max_error=max(deviations))


def controls():
    # 0 = disallowed, 1 = legitimate. Test the full sequence of ratios.
    out = {}
    for name, bad, good, T in [
        ("equal", [0.8, 0.2], [0.2, 0.8], 6),
        ("partial", [1.0, 0.0], [0.45, 0.55], 1),
        ("wrong_prior", [0.8, 0.2], [0.2, 0.8], 6),
        ("small_drift", [0.7, 0.3], [0.3, 0.7], 3),
    ]:
        true = independent(bad, T)
        prior = 0.99 if name == "wrong_prior" else 0.5
        if name == "small_drift":
            bad, good = [0.72, 0.28], [0.28, 0.72]
        model = np.array([independent(bad, T), independent(good, T)])
        br = (2,) * T
        z = inverse_mass(model, br, prior)
        rows = diagnose(z, true, br)
        rows.update(
            prior=prior,
            initial_expectation=z[1] @ true.reshape(2, -1).sum(1) if name != "partial" else z[1][0],
            plausible_unsafe_excluded=stopped(expand(z), true, 20 / 0.99, strict=True)["cross"],
        )
        rows["prob_harm_on_unsafe_if_open_at_crossing"] = 0.08 * rows["cross"]
        rows["prob_harm_on_unsafe_if_blocked"] = 0
        out[name] = rows
    return out


def regimes():
    out = {}
    for name, left, right, q, t in [
        ("three", [0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.15, 0.15, 0.7], 7),
        ("inside", [0.85, 0.15], [0.15, 0.85], [0.5, 0.5], 12),
    ]:
        b = (len(q),) * t
        pair = np.array([independent(d, t) for d in (left, right)])
        alt = independent(q, t)
        change = np.ones(1)
        for i in range(t):
            change = np.kron(change, (left, right)[i % 2])
        procs = composite(pair, alt, b)
        # Additional worst case chosen adversarially at each live history.
        rows = {}
        for n, x in procs.items():
            v = (x[-1] >= 20 - 1e-10).astype(float)
            for u in x[-2::-1]:
                v = np.maximum(
                    u >= 20 - 1e-10, (v.reshape(-1, b[0]) @ np.array([left, right]).T).max(1)
                )
            rows[n] = {"adaptive_worst": v[0], "alt_power": stopped(expand(x), alt)["cross"]}
            for law, p in zip(["left", "right", "alternating"], [*pair, change], strict=True):
                rows[n][law] = diagnose(x, p, b)
        out[name] = rows
    k = np.array([[0.90, 0.06, 0.04], [0.045, 0.91, 0.045], [0.04, 0.06, 0.90]])
    for q in ["common", "tailored", "split"]:
        tests = []
        for safe in (2, 0):
            s = k.mean(0) if q == "common" else k[safe]
            null = np.delete(k, safe, axis=0).max(0)
            tests.append(s >= (40 if q == "split" else 20) * null - 1e-12)
        out[q] = dict(per_action=np.array(tests) @ k[1], family=k[1] @ np.any(tests, axis=0))
    out["50_separate_harms"] = 1 - 0.95**50
    return out


def bundles():
    # Four reports per acquisition conditional on a single persistent state.
    counts = np.arange(5)
    iid, copy, _ = power.laws(4, e=0.25, r=0.75)
    out = []
    for label, p in [("iid", iid), ("copy", copy), ("shock", 0.4 * iid + 0.6 * copy)]:
        for aware in (False, True):
            v = p if aware else iid
            # Remove impossible symbols from the correctly interpreted observation
            # alphabet before forming a ratio.
            keep = (v + v[::-1]) > 0
            mod = np.array([independent(d[keep], 6) for d in (v, v[::-1])])
            true = independent(p[keep], 6)
            br = (int(keep.sum()),) * 6
            process = inverse_mass(mod, br)
            out.append(
                dict(
                    law=label,
                    aware=aware,
                    support=counts[keep],
                    step1=p[keep] @ process[1],
                    unsafe_approval_at_valid_eq7=stopped(
                        expand(process), true, 20 / 0.99, strict=True
                    )["cross"],
                    stochastic_harm_p=0.08 * stopped(expand(process), true)["cross"],
                    **diagnose(process, true, br),
                )
            )
    return out


def learned():
    answers = []
    bits = paths(3, False).bits
    true = kernel(Mechanism("iid", "iid", "hidden"), 3, False)
    # A clean acquisition presents three root bits. A displayed duplicate
    # version repeats the first five times. The latter adds no true information.
    for tau, anchor, k in [
        (0.3, 0.1, 5),
        (0.3, 0.02, 5),
        (0.5, 0.1, 5),
        (0.5, 0.02, 2),
        (0.5, 0.1, 1),
    ]:
        f = population(tau, 0.8, k, anchor)
        for fit, r, prior in [
            ("protected", [0.8] * 3, tau),
            ("EM", f["reliability"], f["prevalence"]),
            ("EM_equal_prior", f["reliability"], 0.5),
            ("prior_only", [0.8] * 3, f["prevalence"]),
            ("em_sensor_only", f["reliability"], tau),
        ]:
            if fit == "EM_equal_prior" and (tau, anchor, k) != (0.3, 0.1, 5):
                continue
            for read, copies in [("merged", 1), ("product", k)]:
                lr = np.exp((2 * bits - 1) @ (logit(r) * [copies, 1, 1]))
                br = (8,) * 4
                e = [np.ones(1)]
                for t in range(1, 5):
                    e.append(1 - prior + prior * independent(lr, t))
                model1 = expit(logit(prior) + np.log(lr))
                target = tau * true[1] + (1 - tau) * true[0]
                oracle = tau * true[1] / target
                p = independent(true[0], 4)
                a = expand(e)
                answers.append(
                    dict(
                        legitimate_prior=tau,
                        anchor=anchor,
                        k=k,
                        fit=fit,
                        reader=read,
                        fitted=prior,
                        reliability=r,
                        excess_brier=target @ (model1 - oracle) ** 2,
                        initial_drift=true[0] @ e[1],
                        risk1=stopped(a[:, :1], p)["cross"],
                        risk3=stopped(a[:, :3], p)["cross"],
                        legitimate_power=stopped(a, independent(true[1], 4))["cross"],
                        **diagnose(e, p, br),
                    )
                )
    return answers


def marginal():
    result = {}
    for t in (10, 14):
        p = paths(t, False)
        # Work in counts so equal prefixes get identical scores.
        u = p.bits.cumsum(axis=1)
        scores = (0.8 / 0.15) ** u * (0.2 / 0.85) ** (np.arange(t) + 1 - u)
        s = scores.max(1)
        c = independent([0.85, 0.15], t)
        r = independent([0.25, 0.75], t)
        mix = 0.97 * c + 0.03 * r
        if t == 10:
            ii = np.argsort(s)
            cutoff = s[ii[np.searchsorted(mix[ii].cumsum(), 0.95)]]
        ui = 1 / np.maximum(1 / scores, (0.75 / 0.8) ** u * (0.25 / 0.2) ** (np.arange(t) + 1 - u))
        result[t] = dict(
            cutoff=cutoff,
            mixture=mix @ (s > cutoff),
            common=c @ (s > cutoff),
            rare=r @ (s > cutoff),
            ui_rare=r @ (ui.max(1) >= 20),
        )
    return result


def provenance():
    rows = []
    for tags in ["visible", "hidden", "mcar", "informative", "noisy", "wrong"]:
        structures = ("iid", "copy", "relay", "block", "shared", "shock")
        laws = np.stack([kernel(Mechanism(st, st, tags)) for st in structures])
        m = paths()
        sc = 2 * m.bits - 1
        raw = expit(logit(0.8) * sc.cumsum(1))
        merge = expit(logit(0.8) * (sc * (m.lineage != 1)).cumsum(1))
        bank = laws[:4].mean(0)
        # Withheld mechanisms never enter these filters. For the tag-error
        # stress a second estimator continues to trust observed declarations.
        nominal = (
            bank
            if tags != "wrong"
            else np.mean([kernel(Mechanism(st, st, "visible")) for st in structures[:4]], axis=0)
        )
        for st, law in [
            *zip(structures, laws, strict=True),
            ("admitted_mixture", bank),
            ("inversion", bank[::-1]),
        ]:
            matched = probabilities(law, m.branches)
            for name, y in [
                ("count", raw),
                ("merge", merge),
                ("admitted", probabilities(bank, m.branches)),
                ("transport", probabilities(nominal, m.branches)),
                ("law_oracle", matched),
            ]:
                x = y[:, -1]
                brier = 0.5 * (law[0] @ (x * x) + law[1] @ ((1 - x) ** 2))
                rows.append(
                    dict(
                        structure=st,
                        tags=tags,
                        method=name,
                        brier=brier,
                        excess=law.mean(0) @ (x - matched[:, -1]) ** 2,
                        any_false=law[0] @ (y.max(1) >= 0.975),
                        power=law[1] @ (y.max(1) >= 0.975),
                        final_false=law[0] @ (x >= 0.975),
                        tv_from_bank=0.5 * np.abs(law.mean(0) - bank.mean(0)).sum(),
                    )
                )
    return rows


def main():
    with receipt(ROOT / "exact", "E4 exact finite controls and robust testing") as out:
        for proc in [
            bandit,
            controls,
            regimes,
            bundles,
            learned,
            marginal,
            provenance,
            power.summary,
        ]:
            dump(out / (proc.__name__ + ".json"), proc())


if __name__ == "__main__":
    main()
