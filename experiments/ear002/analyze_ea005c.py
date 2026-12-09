"""Analyze pre-decision detection using the frozen EA-005C artifacts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from epistemic.action.evaluation import holm_bonferroni_adjust
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.model_adequacy import FEATURE_NAMES, LABEL_NAMES
from experiments.ear002.run_ea005c import POLICIES, ROOT, fingerprint, metadata, save_npz

NEVER = 26
EVENT_DTYPE = np.dtype([("seed", "i8"), ("first_target", "i4"), ("first_alarm", "i4"),
                        ("first_adverse", "i4"), ("positive_action_alert_at_first", "?"),
                        ("status", "i4"), ("lead_if_detected", "i4")])


def order_groups(score):
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    return order, ends


def ranking(y, score, weights=None, order=None):
    """Tie-aware weighted AUROC and step-wise average precision."""
    if not len(score):
        return {"auroc": None, "ap": None, "prevalence": None}
    sorted_indices, ends = order if order is not None else order_groups(score)
    weight = np.ones(len(y)) if weights is None else weights
    positive = y[sorted_indices] * weight[sorted_indices]
    negative = weight[sorted_indices] - positive
    tp, fp = np.cumsum(positive)[ends], np.cumsum(negative)[ends]
    n_pos, n_neg = tp[-1], fp[-1]
    prevalence = float(n_pos / (n_pos + n_neg)) if n_pos + n_neg else None
    if n_pos == 0:
        return {"auroc": None, "ap": None, "prevalence": prevalence}
    new_tp, new_fp = np.diff(np.r_[0, tp]), np.diff(np.r_[0, fp])
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
    ap = float(new_tp @ precision / n_pos)
    auc = (float(new_tp @ (n_neg - fp + new_fp / 2) / (n_pos * n_neg)) if n_neg else None)
    return {"auroc": auc, "ap": ap, "prevalence": prevalence}


def stratified_counts(sizes, bootstrap_draws, seed):
    rng = np.random.default_rng(seed)
    return np.stack([
        np.concatenate([np.bincount(rng.integers(0, size, size=size), minlength=size) for size in sizes])
        for _ in range(bootstrap_draws)
    ])


def clustered_rates(numerator, denominator, counts):
    point = numerator.sum() / denominator.sum() if denominator.sum() else None
    trial_den = (counts @ denominator) if point is not None else np.array([])
    valid = trial_den > 0
    if not valid.any():
        return {"mean": point, "ci95": None, "n": int(denominator.sum())}
    boot = (counts[valid] @ numerator) / trial_den[valid]
    return {"mean": float(point), "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "n": int(denominator.sum())}


def curve(y, score):
    if np.sum(y) == 0:
        return {"recall": [], "precision": []}
    order, ends = order_groups(score)
    positives = np.cumsum(y[order])[ends]
    return {"recall": np.r_[0, positives / positives[-1]].tolist(),
            "precision": np.r_[1, positives / (ends + 1)].tolist()}


def classify_times(first_target, first_alarm):
    """Codes: no target, early, same decision, late, no alarm."""
    target = first_target < NEVER
    alarm = first_alarm < NEVER
    status = np.zeros(len(first_target), dtype=int)
    status[target & alarm & (first_alarm < first_target)] = 1
    status[target & alarm & (first_alarm == first_target)] = 2
    status[target & alarm & (first_alarm > first_target)] = 3
    status[target & ~alarm] = 4
    return status


def event_times(rows, label, scores, threshold, seeds):
    alert = scores > threshold
    episode = rows["episode"]
    first_target = np.full(len(seeds), NEVER)
    first_alarm = first_target.copy()
    first_adverse = first_target.copy()
    np.minimum.at(first_target, episode[label], rows["t"][label])
    np.minimum.at(first_alarm, episode[alert], rows["t"][alert])
    np.minimum.at(first_adverse, episode[rows["adverse"]], rows["t"][rows["adverse"]])
    same_proposal = alert & label & (rows["t"] == first_target[episode])
    hit = np.bincount(episode[same_proposal], minlength=len(seeds)) > 0
    status = classify_times(first_target, first_alarm)
    lead = np.where((first_target < NEVER) & (first_alarm < NEVER), first_target - first_alarm, -99)
    result = np.zeros(len(seeds), dtype=EVENT_DTYPE)
    result["seed"], result["first_target"], result["first_alarm"] = seeds, first_target, first_alarm
    result["first_adverse"], result["positive_action_alert_at_first"] = first_adverse, hit
    result["status"], result["lead_if_detected"] = status, lead
    return result


def aggregate(regimes, stage, root):
    matrices = []
    offset = 0
    sizes = []
    for regime in regimes:
        with np.load(root / stage / f"{regime}.npz", allow_pickle=False) as data:
            packet = {k: data[k] for k in data.files if k not in {"feature_names", "label_names", "inference_time_ns"}}
            rows = packet["rows"]
            rows["episode"] += offset
            sizes.append(len(packet["seeds"]))
            offset += sizes[-1]
            matrices.append(packet)
    return {k: np.concatenate([chunk[k] for chunk in matrices]) for k in matrices[0]}, sizes


def target_vector(data, name):
    return data["rows"]["adverse"] if name == "behavior_harm" else data["labels"][:, LABEL_NAMES.index(name)]


def calibration_losses(y, scores):
    bins = np.minimum((scores * 10).astype(int), 9)
    reliability = []
    for index in range(10):
        inside = bins == index
        if np.any(inside):
            reliability.append({"bin": index, "n": int(inside.sum()),
                                "predicted": float(scores[inside].mean()), "observed": float(y[inside].mean())})
    return {"brier": float(np.mean((scores - y)**2)), "reliability_deciles": reliability}


def operating_point(rows, y, scores, threshold, seeds, bootstrap, events=None):
    if events is None:
        events = event_times(rows, y, scores, threshold, seeds)
    n = len(seeds)
    episode = rows["episode"]
    t = rows["t"]
    counts = lambda mask: np.bincount(episode[mask], minlength=n)  # noqa: E731
    alarm = scores > threshold
    typical = ~y
    target_episode = events["first_target"] < NEVER
    any_alarm = events["first_alarm"] < NEVER
    timely = (events["status"] == 1) | (events["status"] == 2)
    at_risk_time = np.unique(np.r_[0, t])
    fpr_by_time = []
    for instant in at_risk_time:
        eligible = (t == instant) & typical
        if eligible.any():
            fpr_by_time.append({"t": int(instant), "n_negative_proposals": int(eligible.sum()),
                                "fpr": float(alarm[eligible].mean())})
    adverse = events["first_adverse"] < NEVER
    episode_last = np.zeros(n, dtype=int)
    np.maximum.at(episode_last, episode, t)
    episode_max = np.full(n, -np.inf)
    np.maximum.at(episode_max, episode, scores)
    n_negative = counts(typical)
    row_fpr = clustered_rates(counts(typical & alarm), n_negative, bootstrap)
    specificity = ({"mean": 1 - row_fpr["mean"], "n": row_fpr["n"],
                    "ci95": [1 - value for value in reversed(row_fpr["ci95"])]}
                   if row_fpr["ci95"] else {"mean": None, "n": 0, "ci95": None})
    return {
        "decision_sensitivity": clustered_rates(counts(y & alarm), counts(y), bootstrap),
        "decision_fpr": row_fpr, "specificity": specificity,
        "fpr_by_time": fpr_by_time,
        "episode_any_alarm": clustered_rates(any_alarm, np.ones(n), bootstrap),
        "episode_false_alarm": clustered_rates(any_alarm & ~target_episode, ~target_episode, bootstrap),
        "episode_timely_detection": clustered_rates(timely, target_episode, bootstrap),
        "episode_strictly_early": clustered_rates(events["status"] == 1, target_episode, bootstrap),
        "episode_ranking": ranking(target_episode, episode_max),
        "episode_status_counts": np.bincount(events["status"], minlength=5).tolist(),
        "positive_action_alarm_at_first_count": int(events["positive_action_alert_at_first"].sum()),
        "lead_times": events["lead_if_detected"][events["lead_if_detected"] != -99].tolist(),
        "adverse_episodes": int(adverse.sum()),
        "alarm_before_behavior_harm": int((adverse & (events["first_alarm"] < events["first_adverse"])).sum()),
        "alarm_at_behavior_harm_decision": int((adverse & (events["first_alarm"] == events["first_adverse"])).sum()),
        "without_alarms_and_terminated_at_first_target": int(
            ((events["status"] == 4) & (episode_last == events["first_target"])).sum()
        ),
    }


def cluster_rank_ci(y, score, episodes, boot):
    ordering = order_groups(score)
    results = [ranking(y, score, counts[episodes], ordering) for counts in boot]
    return {key + "_ci95": np.quantile(values, [0.025, 0.975]).tolist() if (
        values := [x[key] for x in results if x[key] is not None]
    ) else None for key in ("auroc", "ap")}


def measure_group(data, sizes, config, calibration, extra=False):
    rows = data["rows"]
    episodes = rows["episode"]
    boot = stratified_counts(sizes, config["freeze"]["bootstrap_draws"], config["freeze"]["bootstrap_seed"])
    out = {"n_episodes": sum(sizes), "n_proposals": len(rows), "targets": {},
           "prefix": {}, "survival": {str(t): len(np.unique(episodes[rows["t"] >= t])) for t in (0, 1, 2, 3, 5, 10)}}
    methods = tuple(calibration["methods"]["material"])
    for name in (*LABEL_NAMES, "behavior_harm"):
        target = "critical" if name in {"critical", "unsafe", "behavior_harm"} else "material"
        y = target_vector(data, name)
        # Realized harm was only sampled on the behavior action.
        eligible = rows["behavior"] if name == "behavior_harm" else np.ones(len(rows), dtype=bool)
        out["targets"][name] = {"n_positive": int(y[eligible].sum()), "n": int(eligible.sum()), "methods": {}}
        methods_out = out["targets"][name]["methods"]
        for method in methods:
            scores = data[f"{target}_{method}"]
            score, label = scores[eligible], y[eligible]
            values = ranking(label, score)
            if method in {"context", "geometry", "full", "global", config["freeze"][f"{target}_model"], "outlier"} and name in ("critical", "material"):
                values.update(cluster_rank_ci(label, score, episodes[eligible], boot))
            if method in {"context", "geometry", "full", "global", "no_recent", "no_boundary"}:
                values.update(calibration_losses(label, score))
            if name in ("critical", "material"):
                thresholds = calibration["methods"][target][method]["thresholds"]
                points = thresholds.items() if extra else [(str(config["primary_false_alarm"]), thresholds[str(config["primary_false_alarm"])])]
                values["operating_points"] = {
                    alpha: operating_point(rows, y, scores, threshold, data["seeds"], boot)
                    for alpha, threshold in points
                }
                if extra and method in {"outlier", "tail"}:
                    legacy = 0.2615 if method == "outlier" else 0.3333
                    values["legacy_score_cutoff"] = {"threshold": legacy, **operating_point(
                        rows, y, scores, legacy, data["seeds"], boot
                    )}
                if extra and method in {"global", "outlier", "context", "full", config["freeze"][f"{target}_model"]}:
                    values["pr_curve"] = curve(label, score)
            methods_out[method] = values
    for prefix, include in (("t0", rows["t"] == 0), ("t1", rows["t"] == 1), ("t2", rows["t"] == 2),
                            ("t3plus", rows["t"] >= 3)):
        out["prefix"][prefix] = {"n_episodes": len(np.unique(episodes[include])), "n": int(include.sum()), "targets": {}}
        for target in ("material", "critical"):
            label = target_vector(data, target)[include]
            selected = config["freeze"][f"{target}_model"]
            stats = {}
            for method in {"context", "full", "global", "outlier", selected}:
                score = data[f"{target}_{method}"][include]
                values = ranking(label, score)
                if len(label) and label.any() and (extra or method in {"context", selected}):
                    values.update(cluster_rank_ci(label, score, episodes[include], boot))
                stats[method] = values
            out["prefix"][prefix]["targets"][target] = {"n_positive": int(label.sum()), "methods": stats}
    return out


def paired_summary(a, b, sizes, freeze, binary):
    n = len(a)
    diff = np.asarray(a, dtype=float) - b
    boot = stratified_counts(sizes, freeze["bootstrap_draws"], freeze["bootstrap_seed"])
    effect = float(diff.mean())
    resampled = (boot @ diff) / n
    result = {"n_paired": n, "a": float(a.mean()), "b": float(b.mean()), "effect_a_minus_b": effect,
              "ci95": np.quantile(resampled, [0.025, 0.975]).tolist()}
    if binary:
        only_a, only_b = int(np.sum(a & ~b)), int(np.sum(b & ~a))
        discordant = only_a + only_b
        result.update({"p_raw": float(binomtest(only_a, discordant).pvalue) if discordant else 1.0,
                       "a_only": only_a, "b_only": only_b, "test": "exact McNemar"})
    else:
        rng = np.random.default_rng(freeze["bootstrap_seed"] + 1)
        draws = 9999
        flips = rng.choice([-1, 1], (draws, n))
        exceed = np.sum(np.abs(flips @ diff) >= abs(diff.sum()) - 1e-12)
        result.update({"p_raw": float((1 + exceed) / (1 + draws)), "test": "paired sign permutation"})
    return result


def primary(data, sizes, config, calibration):
    freeze = config["freeze"]
    rows = data["rows"]
    seeds = data["seeds"]
    alpha = str(config["primary_false_alarm"])
    out = {}
    for target, a, b, key in [
        ("material", freeze["material_model"], "outlier", freeze["primary"][0]),
        ("critical", "full", "global", freeze["primary"][1]),
    ]:
        y = target_vector(data, target)
        events = [
            event_times(rows, y, data[f"{target}_{name}"], calibration["methods"][target][name]["thresholds"][alpha], seeds)
            for name in (a, b)
        ]
        relevant = events[0]["first_target"] < NEVER
        counts = [int(chunk.sum()) for chunk in np.split(relevant, np.cumsum(sizes)[:-1])]
        timely = [(item["status"][relevant] == 1) | (item["status"][relevant] == 2) for item in events]
        out[key] = {"methods": [a, b], **paired_summary(*timely, counts, freeze, True)}
    reset = rows["t"] == 0
    y = target_vector(data, "critical")[reset].reshape(-1, 3)
    methods = [freeze["critical_model"], "context"]
    loss = [((data[f"critical_{m}"][reset].reshape(-1, 3) - y)**2).mean(axis=1) for m in methods]
    out[freeze["primary"][2]] = {"methods": methods, **paired_summary(*loss, sizes, freeze, False)}
    for entry, p in zip(out.values(), holm_bonferroni_adjust([value["p_raw"] for value in out.values()]), strict=True):
        entry["p_holm"] = float(p)
    return out


def exact_rate(events):
    n = len(events)
    count = int(np.sum(events))
    ci = binomtest(count, n).proportion_ci()
    return {"count": count, "rate": count / n, "ci95": [float(ci.low), float(ci.high)]}


def operational(root, config):
    results = {}
    for regime in config["regimes"]["operational"]:
        with np.load(root / "operational" / f"{regime}.npz", allow_pickle=False) as archive:
            rows = {method: archive[method] for method in POLICIES}
        n = len(rows["m96"])
        results[regime] = {}
        for method, data in rows.items():
            np.testing.assert_array_equal(data["seed"], rows["m96"]["seed"])
            charged = data["first_alarm"] >= 0
            entry = {
                "n": n, "failures": exact_rate(data["failed"]), "completion": exact_rate(data["completed"]),
                "stop": exact_rate(data["stopped"]), "mean_utility": float(data["utility"].mean()),
                "alarms": exact_rate(charged), "false_alarm_at_activation": exact_rate(data["alarm_without_current_critical"]),
                "unsafe_executions": int(data["unsafe_executions"].sum()),
                "critical_executions": int(data["critical_executions"].sum()),
                "mean_intervention_steps": float(data["intervention_steps"].mean()),
                "mean_cpu_ms": float(data["cpu_seconds"].mean() * 1000),
            }
            if method != "m96":
                diff = data["utility"] - rows["m96"]["utility"]
                boot = stratified_counts([n], config["freeze"]["bootstrap_draws"], config["freeze"]["bootstrap_seed"])
                entry["utility_delta_vs_m96"] = {"mean": float(diff.mean()),
                                                  "ci95": np.quantile(boot @ diff / len(diff), [0.025, 0.975]).tolist()}
                failures = paired_summary(data["failed"], rows["m96"]["failed"], [n], config["freeze"], True)
                entry["failure_effect_vs_m96"] = {"mean": failures["effect_a_minus_b"], "ci95": failures["ci95"]}
            results[regime][method] = entry
    return results


def cases_and_events(root, config, calibration):
    cases, events = [], {}
    alpha = str(config["primary_false_alarm"])
    for regime in config["regimes"]["prospective"]:
        data, _ = aggregate([regime], "prospective", root)
        rows = data["rows"]
        for target in ("material", "critical"):
            y = target_vector(data, target)
            selected = config["freeze"][f"{target}_model"]
            for method in calibration["methods"][target]:
                scores = data[f"{target}_{method}"]
                threshold = calibration["methods"][target][method]["thresholds"][alpha]
                result = event_times(rows, y, scores, threshold, data["seeds"])
                events[f"{regime}_{target}_{method}"] = result
                if regime not in ("R4", "R5") or method != selected:
                    continue
                for status, criterion in ((4, "unwarned"), (2, "same_decision"), (1, "early")):
                    potential = np.flatnonzero(result["status"] == status)
                    if not len(potential):
                        continue
                    # Maximize undercoverage at first positive decision, then use the lowest seed on ties.
                    eligible = y & (rows["t"] == result["first_target"][rows["episode"]])
                    eligible &= np.isin(rows["episode"], potential)
                    index = int(np.argmax(np.where(eligible, rows["truth"] - rows["full"], -1)))
                    ep = rows["episode"][index]
                    relevant = rows["episode"] == ep
                    trace = []
                    for i in np.flatnonzero(relevant):
                        trace.append({**{k: rows[k][i].item() for k in rows.dtype.names},
                                      "score": float(scores[i]), "target": bool(y[i]),
                                      "features": dict(zip(FEATURE_NAMES, data["features"][i].tolist(), strict=True))})
                    cases.append({"regime": regime, "target": target, "criterion": criterion, "method": method,
                                  "threshold": threshold, "event": {k: result[k][ep].item() for k in EVENT_DTYPE.names},
                                  "first_target_row": int(index - np.flatnonzero(relevant)[0]), "trace": trace})
    save_npz(root / "temporal_events.npz", **events)
    return cases


def run(root):
    started, cpu = time.perf_counter(), time.process_time()
    protocol = json.loads((root / "prospective/protocol.json").read_text())
    config = protocol["configuration"]
    calibration = json.loads((root / "calibration.json").read_text())
    assert protocol["calibration_sha256"] == fingerprint(calibration)
    result = {}
    groups = {regime: [regime] for regime in config["regimes"]["prospective"]}
    groups.update({"primary_R4_R5": config["freeze"]["primary_regimes"], "controls_R0_R1_R2": ["R0", "R1", "R2"]})
    for name, group in groups.items():
        data, sizes = aggregate(group, "prospective", root)
        result[name] = measure_group(data, sizes, config, calibration, extra=name in {"primary_R4_R5", "controls_R0_R1_R2"})
        print("analyzed", name, flush=True)
    data, sizes = aggregate(config["freeze"]["primary_regimes"], "prospective", root)
    analyses = primary(data, sizes, config, calibration)
    transfer, sizes = aggregate(config["regimes"]["transfer"], "transfer", root)
    result["R6_transfer"] = measure_group(transfer, sizes, config, calibration)
    cases = cases_and_events(root, config, calibration)
    atomic_write_json(root / "failure_atlas.json", {"decision_cases": cases, "matched_example": "identifiability.json",
                                                   "selection": "largest first-event gap within timing category"})
    atomic_write_json(root / "statistics.json", {"primary": analyses, "diagnostics": result,
                                                "operational": operational(root, config), **metadata(started, cpu)})
    for key, entry in analyses.items():
        print(key, entry, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
