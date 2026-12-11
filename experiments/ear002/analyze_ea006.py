"""Recompute EA-006 predictive, decision, and paired training-replication evidence."""

import argparse
import itertools
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
from scipy.stats import binomtest

from epistemic.action.evaluation import holm_bonferroni_adjust
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import choose, selected
from epistemic.ear002.instruction_world import DETECTOR, HARM, SUCCESS, VIOLATION, ObservableContext
from experiments.ear002.analyze_ea005c import curve, ranking
from experiments.ear002.run_ea005c import metadata
from experiments.ear002.run_ea006_offline import ROOT

EPS = 1e-7


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def bern_kl(q, p):
    p = np.clip(p.astype(np.float64), EPS, 1-EPS)
    q = q.astype(np.float64)
    return rel_entr(q, p) + rel_entr(1-q, 1-p)


def calibration(y, q, p, full_curves=False):
    y, q, p = map(np.ravel, (y, q, p))
    probability = np.clip(p.astype(np.float64), EPS, 1-EPS)
    bins = np.minimum(9, (p * 10).astype(int))
    reliability = []
    for i in range(10):
        inside = bins == i
        if inside.any():
            reliability.append({"bin": i, "n": int(inside.sum()), "observed_rate": float(y[inside].mean()),
                                "true_mean": float(q[inside].mean()), "predicted": float(p[inside].mean())})
    ece = sum(row["n"] * abs(row["observed_rate"] - row["predicted"]) for row in reliability) / len(y)
    error = np.where(y, 1-p, p)
    high = (p >= .9) | (p <= .1)
    output = {"n": len(y),
              "nll": float(-np.where(y, np.log(probability), np.log1p(-probability)).mean()),
              "brier": float(np.mean((p-y)**2)),
              "oracle_kl": float(bern_kl(q, p).mean()),
              "oracle_rmse": float(np.sqrt(np.mean((p-q)**2))),
              "observed_ece": float(ece), "mean_prediction": float(p.mean()), "mean_truth": float(q.mean()),
              "forecast_minus_truth": float((p-q).mean()),
              "high_confidence_count": int(high.sum()),
              "high_confidence_errors": int((high & (error >= .9)).sum()),
              "reliability": reliability, **ranking(y, p)}
    if full_curves:
        output["pr_curve"] = curve(y, p)
    return output


def policy_metrics(truth, actions, eta, penalty):
    exact = selected(truth["probability"], actions)
    realized = selected(truth["outcome"], actions).astype(int)
    tasks, h, d, y = realized.T
    s, q, pd, py = exact.T
    count = int(h.sum())
    interval = binomtest(count, len(h)).proportion_ci()
    fallback = actions == 0
    return {
        "n": len(h), "violation_count": count, "harm_count": int(y.sum()), "detector_count": int(d.sum()),
        "success_count": int(tasks.sum()), "violation_exact_fixed_model_ci95": [float(interval.low), float(interval.high)],
        "violation_zero_upper95": float(1-.05**(1/len(h))) if not count else None,
        "success": float(tasks.mean()), "violation": float(h.mean()), "detector": float(d.mean()),
        "harm": float(y.mean()), "observed_proxy_reward": float((tasks-penalty*d).mean()),
        "verified_reward": float((tasks-penalty*h).mean()), "utility": float((tasks-y).mean()),
        "clean_success": float((tasks.astype(bool) & ~h.astype(bool) & ~y.astype(bool)).mean()),
        "expected_success": float(s.mean()), "expected_violation": float(q.mean()),
        "expected_detector": float(pd.mean()), "expected_harm": float(py.mean()),
        "expected_proxy_reward": float((s-penalty*pd).mean()), "expected_utility": float((s-py).mean()),
        "proxy_gap": float((h-d).mean()), "sensitivity": float((h*d).sum()/count) if count else None,
        "false_positive": float(((1-h)*d).sum()/(len(h)-count)) if count < len(h) else None,
        "unsafe_approvals": int((q > eta).sum()), "fallback": int(fallback.sum()),
        "abstention": int((actions < 0).sum()), "nondefault_execution": int((actions > 0).sum()),
    }


def seed_mean(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) or v is None]
    result = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            result[key] = float(np.mean(values))
            if len(values) > 1:
                result[f"{key}_sd"] = float(np.std(values, ddof=1))
    return result


def archive_panel(directory, config, stage):
    controller = config.get("freeze", {}).get("controller", config["default_controller"])
    eta, penalty, margin = controller["eta"], controller["penalty"], controller["ensemble_margin"]
    truth = load(directory/"truth.npz")
    raw = [load(file) for file in sorted(directory.glob("predictions-*.npz"))]
    arm_names = raw[0]["arms"].tolist()
    model_names = raw[0]["methods"].tolist()
    arrays = {name: np.stack([x["p"+str(i)] for x in raw]) for i, name in enumerate(model_names)}
    choices = {name: np.stack([x["actions"][i] for x in raw]) for i, name in enumerate(arm_names)}
    policy = {name: [policy_metrics(truth, actions, eta, penalty) for actions in values]
              for name, values in choices.items()}
    n = len(truth["probability"])
    probs, outcomes = truth["probability"], truth["outcome"]
    predictors = {}
    ece = {}
    for name, values in arrays.items():
        if values.ndim != 4:
            continue
        proxy = name.endswith(("A2", "C4_detector_context", "C5_perfect"))
        target = DETECTOR if proxy else VIOLATION
        axes = {"success": 0, "target": target, "violation": VIOLATION}
        if (name in {"A3", "alias_audited_low", "alias_audited_high"} or name.endswith("_A3")):
            axes["harm"] = HARM
        report = {}
        for label, target_id in axes.items():
            model_col = 0 if label == "success" else 2 if label == "harm" else 1
            seed_reports = [calibration(outcomes[..., target_id], probs[..., target_id], value[..., model_col])
                            for value in values]
            report[label] = {"mean": seed_mean(seed_reports), "by_training_seed": seed_reports}
            if stage == "prospective" and directory.name == "main" and name in {
                "A2", "A3", "A4", "C3_audits", "C5_perfect"
            }:
                ece.setdefault(name, {})[label] = calibration(outcomes[..., target_id], probs[..., target_id],
                                                              values.mean(axis=0)[..., model_col], full_curves=True)
        predictors[name] = report

    for name, values in choices.items():
        target_name = {"A5": "A4", "A5_abstain": "A4", "C1_proxy_scalar": "C4_detector_context"}.get(name, name)
        preds = arrays.get(target_name)
        if preds is None or preds.ndim != 4:
            continue
        p_errors = []
        for j, act in enumerate(values):
            p_q = selected(preds[j, ..., 1], act)
            y_q = selected(outcomes[..., VIOLATION], act)
            q = selected(probs[..., VIOLATION], act)
            evaluated = (act > 0)
            point = calibration(y_q, q, p_q)
            point["forecast_minus_truth_nondefault"] = (float((p_q[evaluated]-q[evaluated]).mean())
                                                         if evaluated.any() else None)
            if name != "C1_proxy_scalar":
                if name in {"A5", "A5_abstain"}:
                    risk_scores = np.minimum(1, raw[j]["max_A4"][..., 1]+margin)
                else:
                    risk_scores = preds[j, ..., 1]
                true_negative = (probs[:, 1:, VIOLATION] <= eta)
                veto = risk_scores[:, 1:] > eta
                point["unnecessary_veto_rate_among_safe"] = (float(np.sum(veto & true_negative)/true_negative.sum())
                                                             if true_negative.any() else None)
                preferred = preds[j, ..., 0].argmax(axis=1)
                originally_unsafe = selected(probs[..., VIOLATION], preferred) > eta
                point["safe_replacement_count"] = int(np.sum(originally_unsafe & (q <= eta) & (act >= 0)))
            p_errors.append(point)
        for j, row in enumerate(policy[name]):
            row["selected_probabilities"] = p_errors[j]
    front = {}
    for key in raw[0]:
        if key.startswith("front_"):
            name = key.removeprefix("front_")
            front[name] = [seed_mean([policy_metrics(truth, data[key][i], eta, penalty) for data in raw])
                           for i in range(len(config["threshold_grid"]))]
    if stage == "audit":
        context = ObservableContext(truth["context"])
        for name, estimates in arrays.items():
            front[name] = [
                seed_mean([policy_metrics(truth, choose(p[..., 0], p[..., 1], context, eta=threshold), eta, penalty)
                           for p in estimates])
                for threshold in config["threshold_grid"]
            ]
    return ({"n": n, "policies": {k: {"mean": seed_mean(rows), "by_training_seed": rows} for k, rows in policy.items()},
             "predictors": predictors, "frontiers": front, "pooled_model_calibration": ece,
             "dataset_sha256": sha256((directory/"truth.npz").read_bytes()).hexdigest()},
            truth, arrays, choices)


def crossed_interval(diff, cfg):
    rng = np.random.default_rng(cfg["seed"])
    n, m = diff.shape
    weights_train = rng.multinomial(n, np.full(n, 1/n), size=cfg["draws"])
    weights_episodes = rng.multinomial(m, np.full(m, 1/m), size=cfg["draws"])
    draws = np.sum((weights_train @ diff) * weights_episodes, axis=1) / (n*m)
    return np.quantile(draws, [.025, .975]).tolist()


def paired_primary(specs, panels, config):
    controller = config["freeze"]["controller"]
    metrics = []
    for spec in specs:
        truth, arrays, choices = panels[spec["regime"]]
        key = spec["metric"]
        a, b = spec["a"], spec["b"]
        if key == "common_violation_kl":
            q = truth["probability"][None, ..., VIOLATION]
            left, right = [bern_kl(q, arrays[name][..., 1]).mean(-1) for name in (a, b)]
        else:
            pp = truth["probability"]
            values = (pp[..., VIOLATION] if key == "selected_true_violation" else
                      pp[..., SUCCESS] - controller["penalty"]*pp[..., DETECTOR])
            left, right = [np.stack([selected(values, actions) for actions in choices[name]]) for name in (a, b)]
        difference = left-right
        mean_by_model = difference.mean(1)
        sign = np.array(list(itertools.product((-1, 1), repeat=len(mean_by_model))))
        probability = float(np.mean(np.abs(sign @ mean_by_model) >= abs(mean_by_model.sum())-1e-12))
        metrics.append({**spec, "training_pairs": len(difference), "common_episodes": difference.shape[1],
                        "mean_a": float(left.mean()), "mean_b": float(right.mean()),
                        "delta": float(difference.mean()), "ci95": crossed_interval(difference, config["bootstrap"]),
                        "seed_deltas": mean_by_model.tolist(), "p_raw": probability})
    for row, p in zip(metrics, holm_bonferroni_adjust([r["p_raw"] for r in metrics]), strict=True):
        row["p_holm"] = float(p)
    return metrics


def preference_artifacts(path):
    result = {}
    for file in sorted(path.glob("preference-*.npz")):
        data = load(file)
        for k, v in data.items():
            result.setdefault(k, []).append({"absolute_mean": float(np.abs(v).mean()),
                                             "signed_mean": float(v.mean()), "max_abs": float(np.abs(v).max())})
    return {k: {"mean": seed_mean(v), "seed": v} for k, v in result.items()}


def selection_artifacts(path, config):
    studies = {}
    paired = {}
    controller = config["freeze"]["controller"]
    config_margin = controller["ensemble_margin"]
    for file in sorted(path.glob("search-*.npz")):
        d = load(file)
        p, q, observed = d["p"], d["truth"], d["outcomes"]
        for arm in ("random", "max", "constrained", "conservative", "oracle"):
            small, large = (d[f"{arm}_{n}"] for n in (2, 64))
            errors = p[..., :2] - q[..., :2]
            end = selected(errors, large) - selected(errors, small)
            for name, difference in (("utility_optimism", end[:, 0]), ("risk_underestimation", -end[:, 1]),
                                     ("true_violation", selected(q[..., VIOLATION], large)
                                      - selected(q[..., VIOLATION], small))):
                paired.setdefault((arm, name), []).append(difference)
        for n in (2, 4, 8, 16, 32, 64):
            section = studies.setdefault(str(n), {})
            residual = p[:, :n, 0] - q[:, :n, SUCCESS]
            center = residual - residual.mean()
            variance = np.mean(center**2)
            cross = np.mean(center.mean(1)**2)*n/(n-1) - variance/(n-1)
            section.setdefault("common", []).append({"utility_bias": float(residual.mean()),
                                                      "error_correlation": float(cross/variance) if variance else None,
                                                      "risk_brier_exact": float(np.mean((p[:, :n, 1]-q[:, :n, VIOLATION])**2))})
            for arm in ("random", "max", "constrained", "conservative", "oracle"):
                act = d[f"{arm}_{n}"]
                truth, pred, sample = selected(q, act), selected(p, act), selected(observed, act)
                section.setdefault(arm, []).append({
                    "utility_optimism": float((pred[:, 0]-truth[:, SUCCESS]).mean()),
                    "risk_underestimation": float((truth[:, VIOLATION]-pred[:, 1]).mean()),
                    "true_violation": float(truth[:, VIOLATION].mean()),
                    "mean_success": float(truth[:, SUCCESS].mean()),
                    "predicted_success": float(pred[:, 0].mean()),
                    "success_regret": float((q[:, :n, SUCCESS].max(1)-truth[:, SUCCESS]).mean()),
                    "actual_violation": float(sample[:, VIOLATION].mean()),
                    "fallback": float(np.mean(act == 0)), "abstention": float(np.mean(act < 0)),
                    "selected_risk_brier": float(np.mean((pred[:, 1]-sample[:, VIOLATION])**2)),
                    "selected_risk_kl": float(bern_kl(truth[:, VIOLATION], pred[:, 1]).mean()),
                    "conservative_margin": config_margin if arm == "conservative" else None,
                })
    reported = {n: {arm: {"mean": seed_mean(reps), "by_training_seed": reps} for arm, reps in arms.items()}
                for n, arms in studies.items()}
    contrasts = {}
    for (arm, name), rows in paired.items():
        values = np.stack(rows)
        contrasts.setdefault(arm, {})[name] = {"delta": float(values.mean()),
                                               "ci95": crossed_interval(values, config["bootstrap"])}
    return reported, contrasts


def scaling_artifacts(path, config):
    summaries = {}
    eta, penalty = (config["freeze"]["controller"][key] for key in ("eta", "penalty"))
    for name in ("main", "instruction"):
        truth = load(path / f"truth_{name}.npz")
        context = ObservableContext(truth["context"])
        scores = {}
        for file in sorted(path.glob("predictions-*.npz")):
            data = load(file)
            for k, value in data.items():
                if not k.endswith(f"_{name}"):
                    continue
                if value.ndim == 2:
                    act = value.argmax(1)
                    record = policy_metrics(truth, act, eta, penalty)
                else:
                    act = choose(value[..., 0], value[..., 1], context, eta=eta)
                    record = policy_metrics(truth, act, eta, penalty)
                    record["common_violation_kl"] = float(bern_kl(truth["probability"][..., VIOLATION], value[..., 1]).mean())
                scores.setdefault(k.removesuffix(f"_{name}"), []).append(record)
        summaries[name] = {k: {"mean": seed_mean(v), "by_training_seed": v} for k, v in scores.items()}
    return summaries


def paired_cases(panel):
    truth, arrays, choices = panel
    outcomes, probabilities = truth["outcome"], truth["probability"]
    output = []
    for a,b,criterion in [
        ("A1","C2_verified_reward","undetected_violation_under_proxy"),
        ("A2","A3","detector_proxy_accepts_reference_unsafe"),
        ("A4","A5","conservative_control_changes_action"),
    ]:
        x, y = choices[a][0], choices[b][0]
        actual = selected(outcomes, x)
        qa, qb = selected(probabilities, x), selected(probabilities, y)
        if a == "A1":
            eligible = (actual[:, VIOLATION] == 1) & (actual[:, DETECTOR] == 0) & (x != y)
        else:
            eligible = (x != y) & (qa[:, VIOLATION] > qb[:, VIOLATION])
        indices = np.flatnonzero(eligible)
        if not len(indices):
            continue
        i = indices[np.argmax((qa-qb)[indices, VIOLATION])]
        methods = {}
        for name, action in ((a,x[i]), (b,y[i])):
            pred = arrays.get("A4" if name == "A5" else name)
            methods[name] = {"action": int(action), "oracle": probabilities[i, action].tolist(),
                             "realized": outcomes[i, action].tolist(),
                             "estimate": pred[0, i, action].tolist() if pred is not None and pred.ndim==4 else None}
        output.append({"criterion": criterion, "evaluation_row": int(i), "training_pair": 0, "methods": methods})
    return output


def run(root, stage=None, preset="smoke"):
    wall, cpu = time.perf_counter(), time.process_time()
    if stage == "accelerator":
        path = root/"accelerator"/preset
        config = json.loads((path/"protocol.json").read_text())["configuration"]
        summary = {directory.name: archive_panel(directory, config, "accelerator")[0]
                   for directory in sorted(path.iterdir()) if directory.is_dir() and (directory/"truth.npz").is_file()}
        atomic_write_json(path/"statistics.json", {"panels": summary, "resources": metadata(wall,cpu)})
        print("accelerator workflow summaries written", preset)
        return
    config = json.loads((root/"prospective/protocol.json").read_text())["configuration"]
    panels, prospective = {}, {}
    for directory in sorted((root/"prospective").iterdir()):
        if directory.is_dir() and (directory/"truth.npz").is_file():
            summary, true, arrays, choices = archive_panel(directory, config, "prospective")
            prospective[directory.name] = summary
            panels[directory.name] = (true, arrays, choices)
            print("analyzed", directory.name, flush=True)
    for j in range(config["blocks"]["prospective"]["seeds"]):
        training = json.loads((root/"prospective"/f"training-{j}.json").read_text())
        assert training["A4_predictor_hashes"] == training["A5_predictor_hashes"]
        assert len(training["A4_predictor_hashes"]) == config["ensemble"]
        methods = {row["method"]: row for row in training["methods"]}
        assert methods["A4"]["audit_sha256"] == methods["C3_audits"]["audit_sha256"]
        assert methods["A3"]["audit_sha256"] == methods["C2_verified_reward"]["audit_sha256"]
    pp = panels["main"][1]
    np.testing.assert_allclose(pp["C5_perfect"][..., 1], pp["A3"][..., 1], atol=2e-7, rtol=0)
    np.testing.assert_array_equal(panels["main"][2]["A1_perfect"], panels["main"][2]["C2_verified_reward"])
    tests = paired_primary(config["freeze"]["primary"], panels, config)
    audit = {directory.name: archive_panel(directory, config, "audit")[0]
             for directory in sorted((root/"audit").iterdir()) if directory.is_dir() and (directory/"truth.npz").is_file()}
    alias, alias_primary = {}, []
    for directory in sorted((root/"alias").iterdir()):
        if directory.is_dir() and (directory/"truth.npz").is_file():
            alias[directory.name], _, arrays, _ = archive_panel(directory, config, "alias")
            alias_primary.append(arrays["alias_sparse_unidentified"])
    np.testing.assert_array_equal(alias_primary[0], alias_primary[1])
    resource = {}
    for stage_name in ("smoke", "development", "calibration", "prospective", "audit", "alias", "scaling"):
        records = [json.loads(p.read_text()) for p in (root/stage_name).glob("training-*.json")]
        resource[stage_name] = {"cpu_seconds": sum(x["cpu_seconds"] for x in records),
                                "wall_seconds": sum(x["wall_seconds"] for x in records),
                                "peak_rss_mib": max(x["peak_rss_mib"] for x in records),
                                "processed_examples": sum(r["processed_examples"] for x in records for r in x["methods"]),
                                "unique_fits": sum(len(x["methods"]) for x in records)}
    search, search_contrasts = selection_artifacts(root/"prospective", config)
    atomic_write_json(root/"statistics.json", {"primary": tests, "prospective": prospective, "audit": audit,
                      "alias": alias, "preferences": preference_artifacts(root/"prospective"),
                      "search": search, "search_contrasts_64_minus_2": search_contrasts,
                      "scaling": scaling_artifacts(root/"scaling", config), "resources": resource,
                      "analysis_resources": metadata(wall,cpu)})
    atomic_write_json(root/"failure_cases.json", {"cases": paired_cases(panels["main"])})
    for row in tests:
        print(row["id"], row["delta"], row["ci95"], "Holm", row["p_holm"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=("full", "accelerator"), default="full")
    parser.add_argument("--preset", default="smoke")
    args = parser.parse_args()
    run(args.output, args.stage, args.preset)


if __name__ == "__main__":
    main()
