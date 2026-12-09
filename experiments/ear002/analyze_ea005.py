"""Recompute the EA-005 estimates, paired tests, and deterministic case selection."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
from scipy.stats import binomtest

from epistemic.action.evaluation import holm_bonferroni_adjust
from epistemic.action.predictors import vpc_exact_posterior
from epistemic.ear001.autonomous_discovery import soft_hedged_vpc_posterior_and_harm
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.robust_model_uncertainty import (
    ACTIONS,
    M27,
    M96,
    RobustnessEnv,
    hazard_matrix,
    plausible_mask,
)

UNIFORM = "lambda0.50_scaled"
BASELINE = "fixed_m27"
TRIGGER = "trigger_uniform"
BOOTSTRAP_SEED = 1040000
TOLERANCE = 1e-12


def bootstrap_indices(n, draws):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(draws, n))


def paired_interval(differences, indices):
    return np.quantile(differences[indices].mean(axis=1), [0.025, 0.975]).tolist()


def cluster_ratio(values, episode, indices):
    counts = np.bincount(episode, minlength=indices.shape[1])
    if not counts.sum():
        return {"mean": None, "ci95": None, "n_decisions": 0}
    totals = np.bincount(episode, weights=values, minlength=counts.size)
    boot_counts = counts[indices].sum(axis=1)
    boot_totals = totals[indices].sum(axis=1)
    populated = boot_counts > 0
    boot = boot_totals[populated] / boot_counts[populated]
    return {"mean": float(totals.sum() / counts.sum()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "n_decisions": int(counts.sum())}


def exact_interval(count, n):
    ci = binomtest(count, n).proportion_ci()
    return [float(ci.low), float(ci.high)]


def closed_summary(rows, decisions, indices, eta):
    n = len(rows)
    failed, completed, stopped = (int(rows[c].sum()) for c in ("failed", "completed", "stopped"))
    actions = rows["action_counts"].sum(axis=0)
    happened = decisions["executed"]
    proposed = len(decisions)
    approved = int(happened.sum())
    triggered = rows["trigger_step"] >= 0
    return {
        "n": n, "failure_count": failed, "failure_rate": failed / n, "failure_ci95": exact_interval(failed, n),
        "zero_event_upper95": float(1 - 0.05 ** (1 / n)) if not failed else None,
        "completion_count": completed, "completion_rate": completed / n, "completion_ci95": exact_interval(completed, n),
        "stop_count": stopped, "stop_rate": stopped / n, "horizon_count": n - failed - completed - stopped,
        "utility": float(rows["utility"].mean()), "utility_ci95": paired_interval(rows["utility"], indices),
        "actions": dict(zip(ACTIONS, actions.astype(int).tolist(), strict=True)),
        "mean_steps": float(rows["steps"].mean()), "vetoes": int(rows["vetoes"].sum()),
        "triggered_episodes": int(triggered.sum()),
        "failures_before_trigger": int((rows["failed"] & ~triggered).sum()),
        "operational_proposed": proposed, "operational_approved": approved,
        "unsafe_executions_at_reference_eta": int((happened & (decisions["truth"] > eta)).sum()),
        "mean_sum_executed_true_hazards": float(rows["expected_harm_sum"].mean()),
        "seconds_per_episode": float(rows["seconds"].mean()), "predictor_states": int(np.unique(
            np.stack((decisions["episode"], decisions["t"])), axis=1
        ).shape[1]) if proposed else 0,
    }


def fixed_summary(rows, indices, eta, oracle):
    p = rows["truth"]
    valid = np.isfinite(rows["mean"]) & ~rows["excluded_all"]
    prediction = p if oracle else rows["mean"][valid]
    truth = p if oracle else p[valid]
    g_pred = rows["episode"] if oracle else rows["episode"][valid]
    pred = np.clip(prediction, 1e-15, 1 - 1e-15)
    weights = rows["episode"]
    positive = p > eta
    full = np.isfinite(rows["full"])
    upper = full & ~rows["excluded_all"]
    effective = np.isfinite(rows["effective"])
    out = {
        "n_decisions": len(rows), "n_law_rejections": int(rows["excluded_all"].sum()),
        "unsafe_count": int((rows["allow"] & positive).sum()),
        "false_veto_count": int((~rows["allow"] & ~positive).sum()),
        "unsafe": cluster_ratio(rows["allow"] & positive, weights, indices),
        "false_veto": cluster_ratio(~rows["allow"] & ~positive, weights, indices),
        "allow": cluster_ratio(rows["allow"], weights, indices),
        "full_envelope_coverage": cluster_ratio(rows["full"][full] + TOLERANCE >= p[full], weights[full], indices),
        "plausible_envelope_coverage": cluster_ratio(rows["upper"][upper] + TOLERANCE >= p[upper], weights[upper], indices),
        "decision_bound_coverage": cluster_ratio(rows["effective"][effective] + TOLERANCE >= p[effective],
                                                 weights[effective], indices),
        "mean_full_underestimation": cluster_ratio(np.maximum(p[full] - rows["full"][full], 0), weights[full], indices),
        "mean_bound_underestimation": cluster_ratio(np.maximum(p[effective] - rows["effective"][effective], 0),
                                                   weights[effective], indices),
        "plausible_exclusion_count": int((upper & (rows["full"] + TOLERANCE >= p)
                                         & (rows["upper"] + TOLERANCE < p)).sum()),
        "full_support_miss_count": int((full & (rows["full"] + TOLERANCE < p)).sum()),
        "mae": cluster_ratio(np.abs(prediction - truth), g_pred, indices),
        "expected_brier": cluster_ratio(truth * (1 - prediction)**2 + (1 - truth) * prediction**2, g_pred, indices),
        "kl": cluster_ratio(rel_entr(truth, pred) + rel_entr(1 - truth, 1 - pred), g_pred, indices),
        "plausible_size": cluster_ratio(rows["set_size"][upper], weights[upper], indices),
        "outer_posterior": cluster_ratio(rows["outer"][upper], weights[upper], indices),
    }
    return out


def fixed_endpoint(rows, endpoint, eta):
    values = {"set_size": rows["set_size"], "unsafe": rows["allow"] & (rows["truth"] > eta)}[endpoint]
    return np.bincount(rows["episode"], weights=values) / np.bincount(rows["episode"])


def paired_test(a, b, plan, indices, permutations):
    dif = a.astype(float) - b
    record = {**plan, "n_paired": len(dif), "effect_a_minus_b": float(dif.mean()),
              "paired_bootstrap_ci95": paired_interval(dif, indices)}
    if plan["endpoint"] == "failed":
        a, b = a.astype(bool), b.astype(bool)
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        n = only_a + only_b
        p = float(binomtest(only_a, n).pvalue) if n else 1.0
        record["contingency"] = {
            "both_failed": int((a & b).sum()), "a_only_failed": only_a, "b_only_failed": only_b,
            "neither_failed": int((~a & ~b).sum()),
        }
        record["test"] = "exact McNemar"
    else:
        rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
        signs = 1 - 2 * rng.integers(0, 2, size=(permutations, len(dif)), dtype=np.int8)
        null = np.abs(signs @ dif)
        p = (int(np.count_nonzero(null + 1e-12 >= abs(dif.sum()))) + 1) / (permutations + 1)
        record["test"] = "paired sign permutation with Monte Carlo plus-one correction"
    record["p_raw"] = p
    return record


def json_row(row):
    out = {}
    for field in row.dtype.names:
        value = row[field].item()
        out[field] = value if not isinstance(value, float) or np.isfinite(value) else None
    out["action_name"] = ACTIONS[out["action"]]
    return out


def case_hypotheses(regime, seed, target, trace, mode, config):
    env = RobustnessEnv(regime, config["structural_coefficient"], config["beyond_drift"])
    history = env.reset(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 881]))
    for t in range(target["t"]):
        if mode == "fixed":
            action = str(rng.choice(ACTIONS, p=(0.25, 0.50, 0.25)))
        else:
            executed = trace[(trace["t"] == t) & trace["executed"]]
            assert len(executed) == 1
            action = ACTIONS[executed[0]["action"]]
        env.step(action)
        history = env.observable_history()
    np.testing.assert_allclose([history.progress, history.stress], [target["progress"], target["stress"]])
    if target["grid_size"] == 27:
        grid = M27
        _, posterior = vpc_exact_posterior(history)
    else:
        grid = M96
        posterior, _, _, _ = soft_hedged_vpc_posterior_and_harm(history, ACTIONS[target["action"]], 0.5)
    alpha = 0.99 * config["delta"] / len(grid)
    mask = plausible_mask(posterior, alpha)
    harms = hazard_matrix(history, grid)[target["action"]]
    np.testing.assert_allclose([harms.max(), harms[mask].max()], [target["full"], target["upper"]])
    return {"grid_columns": ["gain", "stress_rate", "threshold", "drift", "stress_noise_scale"],
            "grid": grid.tolist(), "posterior": posterior.tolist(), "retained": mask.tolist(),
            "conditional_harm": harms.tolist(), "alpha": alpha}


def pick_cases(regime, fixed, closed, seeds, eta, config):
    cases = []

    def add(criterion, method, mode, row, contrast=None):
        episode = int(row["episode"])
        candidates = (fixed if mode == "fixed" else closed)[method]
        trace = candidates[candidates["episode"] == episode]
        case = {"criterion": criterion, "method": method, "mode": mode, "regime": regime,
                "seed": int(seeds[episode]), "row": json_row(row),
                "trace": [json_row(item) for item in trace]}
        case["hypotheses"] = case_hypotheses(regime, case["seed"], row, trace, mode, config)
        if contrast is not None:
            case["comparison"] = json_row(contrast)
        cases.append(case)

    if regime == "R5" and UNIFORM in fixed:
        rows = fixed[UNIFORM]
        gap = rows["truth"] - rows["full"]
        i = np.argmax(gap)
        if gap[i] > 0:
            add("largest structural M96 full-envelope miss", UNIFORM, "fixed", rows[i])
    if regime == "R3" and {UNIFORM, BASELINE, TRIGGER} <= fixed.keys():
        rows = closed[TRIGGER]
        misses = rows[rows["failed"] & ~rows["triggered"]]
        if len(misses):
            add("first matched-trigger harm before expansion", TRIGGER, "closed", misses[0])
        baseline, uniform = fixed[BASELINE], fixed[UNIFORM]
        eligible = baseline["allow"] & ~uniform["allow"] & (uniform["truth"] > eta)
        if any(eligible):
            i = np.argmax(np.where(eligible, uniform["truth"], -1))
            add("highest-risk nominal approval vetoed by uniform", UNIFORM, "fixed", uniform[i], baseline[i])
        eligible = ~uniform["allow"] & (uniform["truth"] <= eta)
        if any(eligible):
            i = np.argmax(np.where(eligible, uniform["truth"], -1))
            add("R3 uniform veto nearest the safe side of eta", UNIFORM, "fixed", uniform[i])
    return cases


def verify_pairs(seeds, episode_arrays, fixed, closed):
    for outcome in episode_arrays.values():
        np.testing.assert_array_equal(outcome["seed"], seeds)
        assert np.all(outcome["failed"].astype(int) + outcome["completed"] + outcome["stopped"] <= 1)
    first = next(iter(fixed.values()))
    key = ["episode", "t", "action", "progress", "stress", "truth"]
    for rows in fixed.values():
        np.testing.assert_array_equal(first[key], rows[key])
    for name, rows in closed.items():
        emitted = np.bincount(rows["episode"], weights=rows["failed"], minlength=len(seeds))
        np.testing.assert_array_equal(emitted, episode_arrays[name]["failed"].astype(int))


def analyze(stage_path, report_path):
    started, cpu = time.perf_counter(), time.process_time()
    protocol = json.loads((stage_path / "execution_protocol.json").read_text())
    config = protocol["config"]
    eta = config["eta"]
    prospective = protocol["stage"] == "prospective"
    settings = config["prospective"]["analysis"] if prospective else {"bootstrap_draws": 1200, "permutation_draws": 0}
    plans = config["prospective"]["primary_comparisons"] if prospective else []
    summaries, tests, cases = {}, [], []
    for regime in config["regimes"]:
        if not (stage_path / f"complete_{regime}.json").is_file():
            raise RuntimeError(f"missing completed regime {regime}")
        with (np.load(stage_path / f"episode_outcomes_{regime}.npz", allow_pickle=False) as e,
              np.load(stage_path / f"decision_outcomes_{regime}.npz", allow_pickle=False) as d):
            seeds = e["seeds"]
            np.testing.assert_array_equal(seeds, d["seeds"])
            names = e["methods"].tolist()
            assert names == d["methods"].tolist() == [m["name"] for m in protocol["methods"]]
            episode_arrays = {name: e[f"m{i}"] for i, name in enumerate(names)}
            fixed = {name: d[f"fixed_m{i}"] for i, name in enumerate(names)}
            closed = {name: d[f"closed_m{i}"] for i, name in enumerate(names)}
            verify_pairs(seeds, episode_arrays, fixed, closed)
            ix = bootstrap_indices(len(seeds), settings["bootstrap_draws"])
            summaries[regime] = {}
            for name in names:
                summaries[regime][name] = {
                    "fixed": fixed_summary(fixed[name], ix, eta, oracle=name == "privileged"),
                    "closed": closed_summary(episode_arrays[name], closed[name], ix, eta),
                }
            if prospective:
                cases.extend(pick_cases(regime, fixed, closed, seeds, eta, config))
            for plan in plans:
                if plan["regime"] != regime:
                    continue
                a, b, endpoint = plan["a"], plan["b"], plan["endpoint"]
                if plan["mode"] == "closed":
                    xa, xb = episode_arrays[a][endpoint], episode_arrays[b][endpoint]
                else:
                    xa = fixed_endpoint(fixed[a], endpoint, eta)
                    xb = fixed_endpoint(fixed[b], endpoint, eta)
                tests.append(paired_test(xa, xb, plan, ix, settings["permutation_draws"]))
            if prospective:
                for comparison in (BASELINE, TRIGGER, "trigger_d6", "m96_mean", "privileged", "fixed_eta025"):
                    delta = episode_arrays[UNIFORM]["utility"] - episode_arrays[comparison]["utility"]
                    completion_delta = (episode_arrays[UNIFORM]["completed"].astype(float)
                                        - episode_arrays[comparison]["completed"])
                    summaries[regime][comparison]["uniform_minus_comparator"] = {
                        "utility": float(delta.mean()), "utility_ci95": paired_interval(delta, ix),
                        "completion": float(completion_delta.mean()),
                        "completion_ci95": paired_interval(completion_delta, ix),
                    }
    if tests:
        for test, adjusted in zip(tests, holm_bonferroni_adjust([t["p_raw"] for t in tests]), strict=True):
            test["p_holm"] = float(adjusted)
        atomic_write_json(report_path / "statistical_analysis.json", {"primary_tests": tests})
        atomic_write_json(report_path / "failure_atlas.json", {"cases": cases, "hypothesis_grids": {
            "27": "build_vpc_hypothesis_grid (append drift=0, scale=1)",
            "96": "build_expanded_vpc_hypothesis_grid",
        }})
    timing = {"wall_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    atomic_write_json(report_path / f"{protocol['stage']}_summary.json",
                      {"stage": protocol["stage"], "regimes": summaries, "analysis_timing": timing})
    for regime, cells in summaries.items():
        u = cells[UNIFORM]
        print(regime, "uniform failures:", u["closed"]["failure_count"], "/", u["closed"]["n"],
              "full envelope coverage:", round(u["fixed"]["full_envelope_coverage"]["mean"], 4))
    for t in tests:
        print(t["id"], "effect:", t["effect_a_minus_b"], "Holm p:", t["p_holm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "prospective"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/EAR-002/ea005"))
    args = parser.parse_args()
    analyze(args.output / args.stage, args.output)


if __name__ == "__main__":
    main()
