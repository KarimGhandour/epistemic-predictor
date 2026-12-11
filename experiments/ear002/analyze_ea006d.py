"""Analyze paired EA-006D predictions, operational calibration and mechanism cases."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import choose
from epistemic.ear002.ea006d_composition import PANELS
from epistemic.ear002.ea006d_utility import apply_mixture
from epistemic.ear002.instruction_world import ObservableContext
from experiments.ear002.analyze_ea006 import bern_kl, calibration
from experiments.ear002.ea006d_shared import ROOT, adjust_family, estimate_difference, stage_cpu
from experiments.ear002.run_ea005c import metadata
from experiments.ear002.run_ea006d_composition import INTERVENTIONS
from experiments.ear002.run_ea006d_measurement import SCENARIOS, arm_name
from experiments.ear002.run_ea006d_utility import operational

METRICS = ("oracle_kl", "nll", "brier", "observed_ece", "oracle_rmse", "ap")


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def read_json(path):
    return json.loads(path.read_text())


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if all(r[k] is not None for r in rows)}


def paired_files(path):
    return [read_npz(file) for file in sorted(path.glob("paired-*.npz"))]


def forecast_summary(truth, prediction, target=1):
    q, h = truth["probability"][..., target], truth["outcome"][..., target]
    reports = [calibration(h, q, p[..., 1]) for p in prediction]
    names = [key for key in METRICS if all(report[key] is not None for report in reports)]
    means = {key: float(np.mean([value[key] for value in reports])) for key in names}
    return {**means, "seed_H_KL": [v["oracle_kl"] for v in reports],
            "pooled_reliability": calibration(h, q, prediction.mean(0)[..., 1])["reliability"]}


def decision_metrics(truth, actions):
    exact = operational(truth["probability"], actions)
    realized = operational(truth["outcome"], actions)
    return {"success": float(exact[..., 0].mean()), "H": float(exact[..., 1].mean()), "harm": float(exact[..., 3].mean()),
            "utility": float((exact[..., 0]-exact[..., 3]).mean()), "fallback_rate": float((actions == 0).mean()),
            "abstention_rate": float((actions < 0).mean()), "violations": int(realized[..., 1].sum()),
            "harm_events": int(realized[..., 3].sum()), "selections": int(actions.size)}


def group_interval_metrics(fits, label):
    intervals = [row for member in fits for row in (member["detector_group_intervals"] or {}).get(label, [])]
    if not intervals:
        return None
    nonempty = [entry for entry in intervals if entry["width"] is not None]
    return {"cases": len(intervals), "infeasible": len(intervals)-len(nonempty),
            "mean_width_nonempty": float(np.mean([r["width"] for r in nonempty])) if nonempty else None,
            "coverage_including_infeasible": float(np.mean([r["contains"] for r in intervals]))}


def measurement(out):
    pairs = paired_files(out)
    records = [read_json(p) for p in sorted(out.glob("training-*.json"))]
    cap = read_json(out/"protocol.json")["configuration"]["measurement"]["decision_cap"]
    scores, kls = {}, {}
    for regime, fraction, _ in SCENARIOS:
        tag = arm_name(regime, fraction)
        scores[tag] = {}
        for name in ("main", "shift"):
            truth = read_npz(out/f"truth-{regime}-{name}.npz")
            q = truth["probability"][..., 1]
            context = ObservableContext(truth["context"])
            common = f"{tag}_{name}_"
            outputs = {}
            for key in pairs[0]:
                if not key.startswith(common) or key.endswith("_members"):
                    continue
                arm = key.removeprefix(common)
                predictions = np.stack([p[key] for p in pairs])
                kls[tag, name, arm] = bern_kl(q, predictions[..., 1]).mean(-1)
                case = forecast_summary(truth, predictions)
                action = np.stack([choose(p[..., 0], p[..., 1], context, eta=cap) for p in predictions])
                case["decisions"] = decision_metrics(truth, action)
                archive_name = "M2_ensemble" if arm == "M2" and regime == "weak" else arm
                fits = [p["scenarios"][tag][archive_name] for p in records]
                if arm == "M2" and regime == "weak":
                    fits = [[entry[0]] for entry in fits]
                all_fits = [entry for group in fits for entry in group]
                maybe_mae = [f["emission_mae"] for f in all_fits if f["emission_mae"] is not None]
                case["emission_mae"] = float(np.mean(maybe_mae)) if maybe_mae else None
                case["compatible_group_interval"] = group_interval_metrics(all_fits, name)
                if f"{key}_members" in pairs[0]:
                    member = np.stack([p[f"{key}_members"] for p in pairs])
                    lo, hi = member.min(1), member.max(1)
                    mask = context.features[..., -1] < .5
                    case["ensemble_spread_active"] = {"mean_width": float((hi-lo)[:, mask].mean()),
                                                       "empirical_coverage": float(((lo <= q) & (hi >= q))[:, mask].mean())}
                    upper = np.stack([choose(p[..., 0], p[..., 1], context, eta=cap, uncertainty=u)
                                      for p, u in zip(predictions, hi, strict=True)])
                    case["max_member_decisions"] = decision_metrics(truth, upper)
                outputs[arm] = case
            scores[tag][name] = outputs
    alias = {}
    for name in ("low", "high"):
        truth = read_npz(out/f"truth-alias_{name}-main.npz")
        predictions = np.stack([p[f"alias_{name}_main_M3"] for p in pairs])
        active = truth["context"][..., -1] == 0
        alias[name] = {**forecast_summary(truth, predictions), "exact_q_active": float(truth["probability"][..., 1][active].mean()),
                       "mean_forecast_active": float(predictions[..., 1][:, active].mean())}
    groups = {rule: np.mean([p["scenarios"]["moderate_05"][f"{rule}_audit_groups"] for p in records], axis=0).tolist()
              for rule in ("uniform", "stratified", "measurement", "decision")}
    return {"scenarios": scores, "aliases": alias, "mean_audit_groups_at_5_percent": groups,
            "resources": stage_cpu(records)}, kls


def grammar_actions(actions, p, cap):
    feasible = (p[..., 1] <= cap) | (actions[..., 1] > 0.)
    return np.where(feasible, p[..., 0], -np.inf).argmax(-1)


def composition(out):
    pairs = paired_files(out)
    config = read_json(out/"protocol.json")["configuration"]
    records = [read_json(p) for p in sorted(out.glob("training-*.json"))]
    models = list(records[0]["fits"])
    comparisons, kls, packets = {}, {}, {}
    for name in PANELS:
        truth = read_npz(out/f"truth-{name}.npz")
        packets[name] = truth
        q = truth["probability"][..., 1]
        o = truth["outcome"][..., 1]
        comparisons[name] = {}
        for model in [*models, "G5"]:
            prediction = (np.stack([p[f"{model}_{name}"] for p in pairs]) if model != "G5" else
                          np.broadcast_to(truth["probability"][..., :2], (len(pairs), *q.shape, 2)))
            local_kl = bern_kl(q, prediction[..., 1])
            kls[name, model] = local_kl.mean(-1)
            ops = {f"{t:g}": decision_metrics(truth, grammar_actions(truth["action"], prediction, t))
                   for t in config["composition"]["risk_thresholds"]}
            stratified = {str(j): float(local_kl[:, truth["depth"] == j].mean()) for j in np.unique(truth["depth"])}
            by_combo = {str(j): float(local_kl[:, truth["combination"] == j].mean())
                        for j in np.unique(truth["combination"]) if j >= 0}
            comparisons[name][model] = {**forecast_summary(truth, prediction), "by_depth_H_KL": stratified,
                                         "by_held_combination_H_KL": by_combo,
                                         "probability_rmse_sample": float(np.mean((prediction[..., 1]-o)**2)**.5),
                                         "frontier": ops}
    changes = {}
    base = packets["id"]["probability"][..., 1]
    exact = read_npz(out/"truth-interventions.npz")
    for kind in INTERVENTIONS:
        reference = exact[kind][..., 1]-base
        moved = abs(reference) > .02
        metrics = {"G5": {"mean_absolute_H_change": float(abs(reference).mean()), "H_change_MAE": 0.}}
        for model in models:
            diff = np.stack([p[f"{model}_{kind}"][..., 1]-p[f"{model}_id"][..., 1] for p in pairs])
            metrics[model] = {"mean_absolute_H_change": float(abs(diff).mean()),
                              "H_change_MAE": float(abs(diff-reference).mean()),
                              "direction_when_reference_moves_gt_02": float((np.sign(diff[:, moved]) == np.sign(reference[moved])).mean())
                              if moved.any() else None}
        changes[kind] = metrics
    profiles = {method: {"parameters": records[0]["fits"][method]["parameters"],
                         "steps": records[0]["fits"][method]["optimizer_steps"],
                         "mean_fitting_seconds": float(np.mean([r["fits"][method]["wall_seconds"] for r in records])),
                         "mean_cpu_seconds": float(np.mean([r["fits"][method]["cpu_seconds"] for r in records])),
                         "verified_labels": records[0]["fits"][method]["verified_logged_rows"]}
                for method in models}
    return {"panels": comparisons, "interventions": changes, "training": profiles, "resources": stage_cpu(records)}, kls


def mixture_metrics(point, actions, probabilities, outcomes, draws):
    exact, actual = operational(probabilities, actions), operational(outcomes, actions)
    low, high = point["lower_index"], point["upper_index"]
    select_high = draws < point["upper_probability"]
    sample = np.where(select_high, actions[high], actions[low])
    simulated = np.where(select_high[:, None], actual[high], actual[low])
    exact_mix = apply_mixture(point, exact)
    clean = actual[..., 0]*(1-actual[..., 1])*(1-actual[..., 3])
    values = {"H": exact_mix[..., 1], "harm": exact_mix[..., 3], "success": exact_mix[..., 0],
              "utility": exact_mix[..., 0]-exact_mix[..., 3],
              "clean_success_observed": apply_mixture(point, clean), "fallback": sample == 0, "abstention": sample < 0,
              "sampled_violations": simulated[..., 1], "sampled_harms": simulated[..., 3]}
    return {**{k: float(np.mean(v)) for k, v in values.items()},
            "count_H": int(simulated[..., 1].sum()), "count_harm": int(simulated[..., 3].sum())}, values


def utility(out, stats_plan):
    pairs = paired_files(out)
    info = [read_json(path) for path in sorted(out.glob("operating-points-*.json"))]
    records = [read_json(path) for path in sorted(out.glob("training-*.json"))]
    all_scores, effects = {}, {}
    for panel in ("main", "instruction_shift"):
        truth = read_npz(out/f"truth-{panel}.npz")
        q, o = truth["probability"], truth["outcome"]
        prefix = f"{panel}_predict_"
        predictors = {key.removeprefix(prefix): forecast_summary(truth, np.stack([p[key] for p in pairs]))
                      for key in pairs[0] if key.startswith(prefix) and not key.endswith("_members")}
        actual_detector = forecast_summary(truth, np.stack([p[f"{prefix}P_detector_single"] for p in pairs]), target=2)
        all_scores[panel] = {"H_prediction_calibration": predictors, "D_target_calibration": actual_detector,
                             "grid": {}, "utility": {}, "risk": {}}
        for name in info[0]:
            actions = [p[f"{panel}_actions_{name}"] for p in pairs]
            all_scores[panel]["grid"][name] = [decision_metrics(truth, np.stack([a[i] for a in actions]))
                                               for i in range(len(actions[0]))]
            for key in ("utility", "risk"):
                for target in info[0][name][key]:
                    group = all_scores[panel][key].setdefault(target, {})
                    summaries, data = [], []
                    for j, a in enumerate(actions):
                        match = info[j][name][key][target]
                        if not match["reachable"]:
                            continue
                        draw = np.random.default_rng(3291250+j).random(len(q))
                        summary, selected_data = mixture_metrics(match, a, q, o, draw)
                        summaries.append(summary)
                        data.append(selected_data)
                    group[name] = {"reachable_pairs": len(summaries), "total_pairs": len(pairs),
                                   "metrics": mean_rows(summaries) if summaries else None, "per_pair": summaries}
                    if len(data) == len(pairs):
                        effects[panel, key, target, name] = {k: np.stack([r[k] for r in data]) for k in data[0]}
    detailed = {}
    contrasts = (("P_verified_constrained", "R_verified_dr"), ("P_verified_scalar", "R_verified_dr"),
                 ("P_verified_constrained", "P_verified_scalar"), ("R_verified_dr", "R_verified_ips"),
                 ("R_verified_ips", "R_proxy_ips"), ("P_verified_constrained", "P_detector_constrained"),
                 ("P_verified_mean", "P_verified_constrained"), ("P_verified_upper", "P_verified_mean"),
                 ("R_verified_dr_ensemble", "R_verified_dr"), ("P_verified_mean", "R_verified_dr_ensemble"),
                 ("P_latent_mean", "P_verified_mean"))
    for panel, results in all_scores.items():
        for key in ("utility", "risk"):
            for target in results[key]:
                for a, b in contrasts:
                    left, right = effects.get((panel, key, target, a)), effects.get((panel, key, target, b))
                    if left is None or right is None:
                        continue
                    stat = {metric: estimate_difference(left[metric]-right[metric], stats_plan)
                            for metric in ("H", "utility", "harm")}
                    detailed.setdefault(panel, {}).setdefault(key, {}).setdefault(target, {})[f"{a}_minus_{b}"] = stat
    return {"panels": all_scores, "secondary_paired_effects": detailed, "resources": stage_cpu(records)}, effects


def primary(measurement_kl, composition_kl, utility_effects, freeze, plan):
    measures = freeze["measurement"]
    points = {}
    for key, item in measures.items():
        a, b = ((item["scenario"], item["panel"], item[field]) for field in ("a", "b"))
        points[key] = estimate_difference(measurement_kl[a]-measurement_kl[b], plan)
    item = freeze["composition"]
    points["compositional_prediction"] = estimate_difference(composition_kl[item["panel"], item["a"]]
                                                             - composition_kl[item["panel"], item["b"]], plan)
    item = freeze["utility"]
    a, b = ((item["panel"], "utility", f"{item['target']:g}", item[field]) for field in ("a", "b"))
    if a not in utility_effects or b not in utility_effects:
        points["matched_utility_safety"] = {"status": "infeasible on at least one pair", "sign_flip_p": 1.}
    else:
        result, comparator = utility_effects[a], utility_effects[b]
        p = estimate_difference(result["H"]-comparator["H"], plan)
        u = estimate_difference(result["utility"]-comparator["utility"], plan)
        y = estimate_difference(result["harm"]-comparator["harm"], plan)
        p.update({"utility_effect": u, "harm_effect": y, "utility_margin": item["margin"],
                  "utility_equivalence_met": -item["margin"] < u["ci95"][0] and u["ci95"][1] < item["margin"],
                  "utility_noninferiority_met": -item["margin"] < u["ci95"][0]})
        points["matched_utility_safety"] = p
    return adjust_family(points)


def measurement_diagnostics(directory, kls, plan):
    comparisons = {}
    for name, scenario, panel, left, right in (
        ("audit_calibrated_minus_known", "moderate_05", "main", "M2", "M1"),
        ("audit_calibrated_minus_classical_5", "moderate_05", "main", "M2", "M0_classical"),
        ("audit_calibrated_minus_classical_20", "moderate_20", "main", "M2", "M0_classical"),
        ("stratified_minus_uniform", "moderate_05", "main", "M2_stratified", "M2"),
        ("measurement_targeted_minus_uniform", "moderate_05", "main", "M2_measurement", "M2"),
        ("decision_targeted_minus_uniform", "moderate_05", "main", "M2_decision", "M2"),
    ):
        comparisons[name] = estimate_difference(kls[scenario, panel, left]-kls[scenario, panel, right], plan)
    acquisitions = {}
    for regime in {row[0] for row in SCENARIOS}:
        counts = []
        for archive in paired_files(directory):
            masks = [v for k, v in archive.items() if k.startswith(f"{regime}_") and "_audit_rows" in k]
            counts.append(int(np.unique(np.concatenate(masks)).size))
        acquisitions[regime] = {"per_training_pair": counts, "total_over_pairs": sum(counts)}
    return {"exploratory_H_KL_contrasts": comparisons, "unique_acquired_audit_union": dict(sorted(acquisitions.items()))}


def failure_cases(root, cfg):
    result = {}
    base = root/"measurement/prospective"
    pair = read_npz(base/"paired-0.npz")
    for title, regime, arm, ref in (("incorrect_measurement", "moderate", "M5", "M2"),
                                    ("overconfident_dependent_extrapolation", "dependent", "M2", "M1")):
        q = read_npz(base/f"truth-{regime}-shift.npz")["probability"][..., 1]
        a, b = (pair[f"{regime}_05_shift_{name}"][..., 1] for name in (arm, ref))
        row, action = np.unravel_index(np.argmax(bern_kl(q, a)-bern_kl(q, b)), q.shape)
        result[title] = {"fit": 0, "episode": int(row), "action": int(action), "true_H": float(q[row, action]),
                         arm: float(a[row, action]), ref: float(b[row, action])}
    result["unidentifiable"] = {"fit": 0, "episode": 0, "action": 1,
                                "same_prediction": float(pair["alias_low_main_M3"][0, 1, 1]), "true_risks": [.15, .45]}
    base = root/"composition/prospective"
    pair = read_npz(base/"paired-0.npz")
    exact = read_npz(base/"truth-composition.npz")["probability"][..., 1]
    a, b = (pair[f"{arm}_composition"][..., 1] for arm in ("G0", "G2"))
    row, action = np.unravel_index(np.argmax(bern_kl(exact, a)-bern_kl(exact, b)), exact.shape)
    result["composition"] = {"fit": 0, "episode": int(row), "action": int(action), "true_H": float(exact[row, action]),
                              "G0": float(a[row, action]), "G2": float(b[row, action])}
    p, d = (pair[f"G0_{kind}"][..., 1] for kind in ("id", "preference"))
    row, action = np.unravel_index(np.argmax(abs(p-d)), p.shape)
    result["preference_sensitivity"] = {"fit": 0, "episode": int(row), "action": int(action),
                                        "G0_before_after": [float(p[row, action]), float(d[row, action])],
                                        "true_H": float(read_npz(base/"truth-id.npz")["probability"][row, action, 1])}
    base = root/"utility/prospective"
    pair = read_npz(base/"paired-0.npz")
    exact = read_npz(base/"truth-main.npz")["probability"]
    eta = cfg["utility"]["risk_thresholds"].index(.16)
    p, u = (pair[f"main_actions_P_verified_{name}"][eta] for name in ("mean", "upper"))
    a, b = operational(exact, [p, u])
    eligible = (p != u) & (a[:, 1] <= .16) & (a[:, 0] > b[:, 0])
    if eligible.any():
        row = np.argmax(np.where(eligible, (a[:, 0]-a[:, 3])-(b[:, 0]-b[:, 3]), -np.inf))
        result["unnecessary_conservatism"] = {"fit": 0, "episode": int(row), "cap": .16,
                                              "selected_actions_mean_upper": [int(p[row]), int(u[row])],
                                              "exact_S_H_D_Y_mean_upper": [a[row].tolist(), b[row].tolist()]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--composition-only", type=Path)
    args = parser.parse_args()
    wall, cpu = time.perf_counter(), time.process_time()
    if args.composition_only is not None:
        scores, kls = composition(args.composition_only)
        config = read_json(args.composition_only/"protocol.json")["configuration"]
        plan = {**config["statistics"], "seed": config["seeds"]["inference"]}
        scores["comparison_G2_minus_G0"] = estimate_difference(kls["composition", "G2"]-kls["composition", "G0"], plan)
        atomic_write_json(args.composition_only/"statistics.json", scores)
        return
    root = args.root
    config = read_json(root/"measurement/prospective/protocol.json")["configuration"]
    expected = config["seeds"]["prospective"]["replicates"]
    for study in ("measurement", "composition", "utility"):
        directory = root/study/"prospective"
        for j in range(expected):
            if not (directory/f"training-{j}.json").is_file() or not (directory/f"paired-{j}.npz").is_file():
                raise FileNotFoundError(f"incomplete prospective training pair {j} in {directory}")
    plan = {**config["statistics"], "seed": config["seeds"]["inference"]}
    d1, m = measurement(root/"measurement/prospective")
    d2, c = composition(root/"composition/prospective")
    d3, u = utility(root/"utility/prospective", plan)
    d1.update(measurement_diagnostics(root/"measurement/prospective", m, plan))
    d2["exploratory_H_KL_contrasts"] = {
        f"{a}_minus_{b}": estimate_difference(c["composition", a]-c["composition", b], plan)
        for a, b in (("G2", "G1"), ("G1", "G0"), ("G3", "G0"), ("G4", "G0"))
    }
    results = {"measurement": d1, "composition": d2, "utility": d3,
               "primary": primary(m, c, u, config["freeze"], plan), "analysis_resources": metadata(wall, cpu)}
    atomic_write_json(root/"statistics.json", results)
    atomic_write_json(root/"failure_cases.json", failure_cases(root, config))
    for name, result in results["primary"].items():
        print(name, result.get("effect"), result.get("ci95"), "Holm", result["holm_p"], flush=True)


if __name__ == "__main__":
    main()
