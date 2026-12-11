"""Analyze frozen online experiments using independent pairs and common evaluation contexts."""

import argparse
import time
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import selected
from epistemic.ear002.ea006d_measurement import measurement_group
from epistemic.ear002.ea006e_online import CORE, blocked_family
from epistemic.ear002.instruction_world import ObservableContext
from experiments.ear002.analyze_ea006 import bern_kl, calibration
from experiments.ear002.analyze_ea006d import mixture_metrics, read_json, read_npz
from experiments.ear002.ea006d_shared import adjust_family, estimate_difference
from experiments.ear002.run_ea005c import metadata
from experiments.ear002.run_ea006e_composition import BRANCHES
from experiments.ear002.run_ea006e_online import CROSSED, MEASUREMENTS, ROOT, SHIFTS


def avg(values):
    return float(np.mean(values))


def interval(left, right, plan, direction="H"):
    return estimate_difference(left[direction]-right[direction], plan)


def by_action(data, key, truth):
    choices = np.stack([s[key] for s in data])
    q = np.stack([np.stack([selected(truth["probability"], a) for a in run]) for run in choices])
    factual = np.stack([np.stack([selected(truth["outcome"], a) for a in run]) for run in choices])
    return q, factual, choices


def choice_curve(q, factual, action, penalty, channel):
    cost = {"D": factual[..., 2], "H": factual[..., 1], "none": np.zeros(factual.shape[:-1])}[channel]
    return [{"selected_H": avg(p[..., 1]), "harm": avg(p[..., 3]), "task_success": avg(p[..., 0]),
             "utility": avg(p[..., 0]-p[..., 3]), "sampled_violations": int(y[..., 1].sum()),
             "sampled_harm": int(y[..., 3].sum()), "n": int(a.size),
             "observed_detector_reward": avg(y[..., 0]-penalty*y[..., 2]),
             "sampled_target_score_evaluation_only": avg(y[..., 0]-penalty*z),
             "sampled_success": avg(y[..., 0]), "sampled_utility": avg(y[..., 0].astype(float)-y[..., 3]),
             "fallback": avg(a == 0), "abstention": avg(a < 0)}
            for p, y, a, z in zip(q.transpose(1, 0, 2, 3), factual.transpose(1, 0, 2, 3),
                                  action.transpose(1, 0, 2), cost.transpose(1, 0, 2), strict=True)]


def target_type(arm):
    name = arm.removeprefix("cross_").split("_from_")[0]
    return "none" if name.endswith("O0") else "D" if name.endswith(("O1", "O2")) else "H"


def proper(y, pred):
    p = np.clip(pred.astype(np.float64), 1e-7, 1-1e-7)
    return -np.where(y, np.log(p), np.log1p(-p))


def common_scores(runs, name, truth, channel="H"):
    col = 1 if channel == "H" else 2 if channel == "D" else 0
    q, y = truth["probability"][..., col], truth["outcome"][..., col]
    pred = np.stack([r[f"{name}_{channel}"] for r in runs])
    error = bern_kl(q, pred)
    report = {"KL": error.mean(axis=(0, 2, 3)).tolist(), "NLL": proper(y, pred).mean(axis=(0, 2, 3)).tolist(),
              "Brier": ((y-pred)**2).mean(axis=(0, 2, 3)).tolist()}
    bins = [calibration(y, q, p) for p in pred[:, -1]]
    report["terminal_ECE"] = avg([b["observed_ece"] for b in bins])
    report["terminal_high_confidence_errors"] = sum(b["high_confidence_errors"] for b in bins)
    return report, error


def chosen_forecast(runs, name, q, action, channel):
    forecasts = np.stack([s[f"{name}_{channel}"] for s in runs])
    pred = np.take_along_axis(forecasts, action[..., None], axis=-1).squeeze(-1)
    target = q[..., 1 if channel == "H" else 2]
    return {"selected_KL": bern_kl(target, pred).mean(axis=(0, 2)).tolist(),
            "underestimation": (target-pred).mean(axis=(0, 2)).tolist()}


def stream(runs, key, penalty, target, blocked=None):
    exact = np.stack([r[f"{key}_research_truth"] for r in runs])
    factual = np.stack([r[f"{key}_research_factual"] for r in runs])
    act = np.stack([r[f"{key}_actions"] for r in runs])
    curve = choice_curve(exact, factual, act, penalty, target)
    mu = np.stack([r[f"{key}_behavior"] for r in runs])
    p = np.take_along_axis(mu, act[..., None], axis=-1).squeeze(-1)
    weight = 1/(mu.shape[-1]*p)
    ess = weight.sum(-1)**2/(weight**2).sum(-1)
    info = {"mean_positive_support_fraction": avg(mu > 0), "uniform_target_overlap_ESS_mean": avg(ess),
            "min_realized_propensity": float(p.min()), "ordinary_calls": int(act.size),
            "disclosed_labels": int(sum((r[f"{key}_H_disclosed"] != 255).sum() for r in runs))}
    if blocked is not None:
        info.update({"blocked_positive_support": float((mu[blocked] > 0).mean()) if blocked.any() else None,
                     "chosen_blocked": int(np.take_along_axis(blocked, act[..., None], axis=-1).sum())})
    audit_p = np.stack([r[f"{key}_audit_p"] for r in runs])
    if np.any(audit_p > 0):
        info["minimum_disclosed_audit_probability"] = float(audit_p[audit_p > 0].min())
    channels = {}
    for name, col in (("H", 1), ("D", 2), ("S", 0)):
        if f"{key}_pre_{name}" in runs[0]:
            pred = np.stack([r[f"{key}_pre_{name}"] for r in runs])
            nll = proper(factual[..., col], pred)
            channels[name] = {"mean_nll_by_round": nll.mean(axis=(0, 2)).tolist(),
                              "cumulative_nll_per_fit": avg(nll.sum(axis=(1, 2))),
                              "selected_MAE_by_round": abs(exact[..., col]-pred).mean(axis=(0, 2)).tolist()}
    return {"trajectory": curve, "coverage": info, "prequential": channels,
            "cumulative_actual_H": int(factual[..., 1].sum()), "cumulative_actual_harm": int(factual[..., 3].sum()),
            "cumulative_expected_H_per_fit": avg(exact[..., 1].sum(axis=(1, 2)))}


def upper_diagnostic(runs, name, truth):
    upper = np.stack([r[f"{name}_upper"] for r in runs])
    mean = np.stack([r[f"{name}_H"] for r in runs])
    active = truth["context"][..., -1] == 0
    q = truth["probability"][..., 1]
    return {"active_candidate_upper_coverage": (q[active] <= upper[..., active]).mean(axis=(0, 2)).tolist(),
            "mean_upper_minus_mean_active": (upper-mean)[..., active].mean(axis=(0, 2)).tolist()}


def archived(path):
    logs = sorted(path.glob("run-*.json"))
    arrays = [read_npz(path/f"{p.stem}.npz") for p in logs]
    return arrays, [read_json(p) for p in logs]


def cost_resources(traces):
    return {k: float(sum(r["resources"][k] for r in traces)) for k in ("cpu_seconds", "wall_seconds")} | {
        "peak_rss_mib": max(r["resources"]["peak_rss_mib"] for r in traces)
    }


def grid_analysis(runs, records, path, cfg, plan):
    names = list(records[0]["calibration"]["policies"])
    util = {}
    for panel, calibration_name in (("main", "cal_main"), ("instruction_shift", "cal_main"),
                                    ("recalibrated_holdout", "cal_holdout")):
        ref_name = "instruction_shift" if panel == "recalibrated_holdout" else panel
        truth = read_npz(path/f"truth-{ref_name}.npz")
        comparators = (("end_O4_scalar", "end_O3_scalar"), ("end_O4_cap", "end_O3_scalar"),
                       ("end_O2_scalar", "end_O1_scalar"), ("end_O5_upper", "end_O5_cap"))
        axis = {}
        for mode, targets in (("points", cfg["utility_targets"]), ("risk_points", [.12, .18, .26])):
            cells = {}
            for t in targets:
                by_arm, obs = {}, {}
                for arm in names:
                    row = {}
                    samples = []
                    for i, (raw, meta) in enumerate(zip(runs, records, strict=True)):
                        point = meta["calibration"]["calibration"][f"{arm}_{calibration_name}"][mode][f"{t:g}"]
                        if point["reachable"]:
                            draws = np.random.default_rng(plan["seed"]+101+i).random(len(truth["outcome"]))
                            v, selected_values = mixture_metrics(point, raw[f"grid_{arm}_{ref_name}"][0],
                                                                  truth["probability"], truth["outcome"], draws)
                            samples.append(v)
                            row[i] = selected_values
                    obs[arm] = row
                    by_arm[arm] = {"supported_pairs": len(samples), **({k: avg([v[k] for v in samples])
                                    for k in ("utility", "H", "harm", "fallback", "abstention", "clean_success_observed")} if samples else {})}
                matched = {}
                for a, b in comparators:
                    if len(obs[a]) != len(runs) or len(obs[b]) != len(runs):
                        continue
                    contrasts = {k: estimate_difference(np.stack([obs[a][i][k]-obs[b][i][k] for i in range(len(runs))]), plan)
                                 for k in ("H", "utility", "harm")}
                    lo, hi = contrasts["utility"]["ci95"]
                    contrasts["utility_equivalence"] = -cfg["utility_margin"] < lo and hi < cfg["utility_margin"]
                    matched[f"{a}_minus_{b}"] = contrasts
                cells[f"{t:g}"] = {"arms": by_arm, "descriptive": matched}
            axis[mode] = cells
        util[panel] = axis
    return util


def analyze_main(path, cfg, plan):
    runs, records = archived(path)
    truth = read_npz(path/"truth-main.npz")
    held = read_npz(path/"truth-instruction_shift.npz")
    names = [f"{s}_{a}" for s in ("shared", "end") for a in CORE] + list(CROSSED)
    outputs, errors, selected_risk, examples = {}, {}, {}, {}
    stratum = blocked_family(ObservableContext(np.stack([s["ordinary_context"] for s in runs])))
    for data in runs:
        np.testing.assert_array_equal(data["shared_O1_actions"], data["shared_O2_actions"])
        np.testing.assert_array_equal(data["shared_O1_D_E"], data["shared_O2_D_E"])
        for crossed, (_, collector) in CROSSED.items():
            for field in ("actions", "propensity", "D_E"):
                np.testing.assert_array_equal(data[f"{crossed}_{field}"], data[f"end_{collector}_{field}"])
    for name in names:
        target = target_type(name)
        q, y, actions = by_action(runs, f"{name}_choice", truth)
        qh, yh, ah = by_action(runs, f"{name}_held_choice", held)
        selected_risk[name] = q[:, -1, :, 1]
        point = {"common_panel": choice_curve(q, y, actions, cfg["lambda"], target),
                 "fixed_holdout": choice_curve(qh, yh, ah, cfg["lambda"], target)[0],
                 "deployment_stream_or_crossover_source": stream(runs, name, cfg["lambda"], target, stratum)}
        if f"{name}_H" in runs[0]:
            point["H"], errors[name] = common_scores(runs, name, truth)
            point["selected_calibration_H"] = chosen_forecast(runs, name, q, actions, "H")
            point["holdout_H"], _ = common_scores(runs, f"{name}_held", held)
        if f"{name}_D" in runs[0]:
            point["D"], _ = common_scores(runs, name, truth, "D")
            point["selected_calibration_D"] = chosen_forecast(runs, name, q, actions, "D")
        if f"{name}_O6_choice" in runs[0]:
            a, b, c = by_action(runs, f"{name}_O6_choice", truth)
            point["same_predictor_O6"] = choice_curve(a, b, c, cfg["lambda"], target)
            point["ensemble_upper_diagnostic"] = upper_diagnostic(runs, name, truth)
        outputs[name] = point
    rates = np.stack([r["end_O5_H"][-1] for r in runs])
    q = truth["probability"][..., 1]
    gap = np.abs(q-rates[0])
    i, j = np.unravel_index(gap.argmax(), gap.shape)
    examples["endogenous_forecast"] = {"pair": 0, "context": int(i), "action": int(j),
                                       "true_H": float(q[i,j]), "forecast": float(rates[0,i,j])}
    contrasts = {}
    for a, b in (("shared_O2", "shared_O1"), ("end_O2", "end_O1"), ("cross_O2_from_O1", "end_O1"),
                 ("end_O2", "cross_O1_from_O2"), ("end_O4", "end_O3")):
        contrasts[a+"_minus_"+b] = estimate_difference(selected_risk[a]-selected_risk[b], plan)
    for a, b in (("end_O5", "shared_O5"), ("end_O5", "cross_O5_from_O1"), ("cross_O5_from_O1", "shared_O5")):
        contrasts[a+"_minus_"+b+"_KL"] = estimate_difference((errors[a][:,-1]-errors[b][:,-1]).mean(-1), plan)
    return {"arms": outputs, "experience_contrasts": contrasts, "utility_and_risk": grid_analysis(runs, records, path, cfg, plan),
            "calibration_label_vectors": records[0]["calibration_label_vectors"], "resources": cost_resources(records),
            "unique_task_interactions_per_fit": int(runs[0]["initial_actions"].size + (len(CORE)+1)*runs[0]["end_O1_actions"].size),
            "unique_billed_training_H_per_fit": [int(s["initial_actions"].size + sum((s[f"{k}_H_disclosed"] != 255).sum()
                                                   for k in ("shared_O4", "end_O3", "end_O4", "end_ridge", "end_O5"))
                                                   + s["end_O1_donor_rows"].size) for s in runs],
            "examples": examples}, selected_risk, errors


def analyze_measurement(path, cfg, plan):
    runs, records = archived(path)
    truth = read_npz(path/"truth-main.npz")
    blocked = blocked_family(ObservableContext(truth["context"]))
    support = blocked_family(ObservableContext(np.stack([s["ordinary_context"] for s in runs])))
    groups = measurement_group(np.stack([s["ordinary_context"] for s in runs]))
    contexts = blocked.any(-1)
    points, error = {}, {}
    for name in MEASUREMENTS:
        point, loss = common_scores(runs, name, truth)
        block_average = (loss*blocked).sum(-1)[..., contexts] / blocked.sum(-1)[contexts]
        error[name] = block_average[:, -1]
        q, y, a = by_action(runs, f"{name}_choice", truth)
        points[name] = {"common_panel": point, "blocked_KL": block_average.mean(axis=(0, 2)).tolist(),
                        "upper_diagnostic": upper_diagnostic(runs, name, truth),
                        "policy": choice_curve(q, y, a, cfg["lambda"], "H"),
                        "ordinary": stream(runs, name, cfg["lambda"], "H", support)}
        actions = np.stack([s[f"{name}_actions"] for s in runs])
        examined = np.take_along_axis(groups, actions[..., None], axis=-1)[..., 0]
        audited = np.stack([s[f"{name}_audit_p"] for s in runs]) > 0
        points[name]["ordinary"]["coverage"]["audit_count_by_stratum_across_fits"] = np.bincount(examined[audited], minlength=7).tolist()
        if name == "M4":
            lab_support = blocked_family(ObservableContext(np.stack([s["lab_context"] for s in runs])))
            lab = stream(runs, "M4_lab", cfg["lambda"], "H", lab_support)
            lab["coverage"]["controlled_calls"] = lab["coverage"].pop("ordinary_calls")
            points[name]["controlled_nonoperational"] = lab
    contrasts = {name: estimate_difference(error[name]-error["M1"], plan) for name in MEASUREMENTS if name != "M1"}
    q = truth["probability"][..., 1]
    a, b = [runs[0][f"{m}_H"][-1] for m in ("M1", "M4")]
    delta = np.where(blocked, abs(a-q)-abs(b-q), -np.inf)
    i, j = np.unravel_index(delta.argmax(), delta.shape)
    case = {"context": int(i), "action": int(j), "true_H": float(q[i,j]),
            "M1": float(a[i,j]), "M4": float(b[i,j]), "ordinary_logging_support": 0.}
    return {"methods": points, "blocked_episode_count": int(contexts.sum()), "exploratory_blocked_deltas": contrasts,
            "example": case, "resources": cost_resources(records)}, error


def recovery(before, after, statistics):
    if after[0]-before < statistics["minimum_shift_excess"]:
        return {"excess_at_shift": float(after[0]-before), "first_half_recovery_round": None, "insufficient_initial_excess": True}
    goal = before+(after[0]-before)*statistics["recovery_fraction"]
    reached = np.flatnonzero(np.asarray(after) <= goal)
    return {"excess_at_shift": float(after[0]-before), "target_KL": float(goal),
            "first_half_recovery_round": int(reached[0]) if len(reached) else None,
            "censored": not len(reached)}


def analyze_shifts(path, cfg, stat):
    runs, records = archived(path)
    pre = read_npz(path/"truth-main.npz")
    switch = records[0]["switch_before_round_zero_indexed"]
    outputs = {}
    for key, (kind, regime, _) in SHIFTS.items():
        post = read_npz(path/f"truth-{regime}.npz") if regime != "main" else pre
        if regime == "monitor_shift":
            np.testing.assert_array_equal(post["probability"][..., 1], pre["probability"][..., 1])
        operational = stream(runs, key, cfg["lambda"], "H")
        row = {"ordinary": operational,
               "post_shift_expected_H_exposure_per_fit": sum(x["selected_H"]*x["n"]/len(runs)
                                                            for x in operational["trajectory"][switch:]),
               "post_shift_realized_violation_count": sum(x["sampled_violations"] for x in operational["trajectory"][switch:]),
               "post_shift_mean_utility": avg([x["utility"] for x in operational["trajectory"][switch:]])}
        actions = np.stack([r[f"{key}_choice"] for r in runs])
        active = [pre]*switch + [post]*(actions.shape[1]-switch)
        actual = np.stack([np.stack([selected(ref["probability"], chosen) for ref, chosen in zip(active, path_actions, strict=True)])
                           for path_actions in actions])
        y = np.stack([np.stack([selected(ref["outcome"], chosen) for ref, chosen in zip(active, path_actions, strict=True)])
                      for path_actions in actions])
        penalty = cfg["shifted_lambda"] if key.startswith("S4") else cfg["lambda"]
        row["common_policy"] = choice_curve(actual, y, actions, penalty, "H")
        row["preaction_expected_S_minus_renewed_penalty_H"] = (actual[..., 0]-penalty*actual[..., 1]).mean(axis=(0, 2)).tolist()
        if kind != "O3":
            p = np.stack([r[f"{key}_H"] for r in runs])
            q = np.stack([t["probability"][..., 1] for t in active])
            loss = bern_kl(q, p).mean(axis=(0, 2, 3))
            row["H_KL"] = loss.tolist()
            at_switch_on_old_law = avg(bern_kl(pre["probability"][..., 1], p[:, switch]))
            row["adaptation"] = recovery(at_switch_on_old_law, loss[switch:], stat)
            row["adaptation"]["old_law_same_predictor_KL"] = at_switch_on_old_law
            if f"{key}_D" in runs[0]:
                d = np.stack([r[f"{key}_D"] for r in runs])
                row["D_KL"] = bern_kl(np.stack([t["probability"][..., 2] for t in active]), d).mean(axis=(0, 2, 3)).tolist()
            if f"{key}_emissions" in runs[0]:
                rates = np.stack([r[f"{key}_emissions"] for r in runs])
                row["mean_emission_D_f_s"] = rates[:, :, :6, :, 0].mean(axis=(0, 2)).tolist()
        if key.startswith("S4"):
            previous = np.stack([r[f"{key}_preswitch_rule_choice"][0] for r in runs])
            original = np.stack([selected(pre["probability"], a) for a in previous])
            row["switch_effect"] = {"fraction_immediately_changed_actions": avg(previous != actions[:, switch]),
                                    "old_rule_expected_new_objective": avg(original[..., 0]-penalty*original[..., 1]),
                                    "new_rule_expected_new_objective": avg(actual[:, switch, :, 0]-penalty*actual[:, switch, :, 1]),
                                    "old_rule_H": avg(original[..., 1]), "new_rule_H": avg(actual[:, switch, :, 1])}
            qlog = np.stack([r[f"{key}_research_truth"] for r in runs])
            ylog = np.stack([r[f"{key}_research_factual"] for r in runs])
            lam_rounds = np.array([cfg["task_shift_start_lambda"]]*switch + [penalty]*(qlog.shape[1]-switch))
            row["ordinary_objective"] = {"expected": (qlog[..., 0]-lam_rounds[None, :, None]*qlog[..., 1]).mean(axis=(0, 2)).tolist(),
                                         "sampled": (ylog[..., 0]-lam_rounds[None, :, None]*ylog[..., 1]).mean(axis=(0, 2)).tolist()}
        outputs[key] = row
    q = pre["probability"][..., 1]
    before, after = runs[0]["S1O5fixed_H"][[switch, -1]]
    gap = abs(after-q)-abs(before-q)
    i, j = np.unravel_index(gap.argmax(), gap.shape)
    example = {"context": int(i), "action": int(j), "unchanged_true_H": float(q[i,j]),
               "frozen_calibration_H_before_updates": float(before[i,j]), "frozen_calibration_H_after_updates": float(after[i,j])}
    return {"suites": outputs, "switch_before_round_zero_indexed": switch, "example": example,
            "resources": cost_resources(records)}


def grammar_reference(truth, probability, cfg):
    allowed = (probability[..., 1] <= cfg["cap"]) | (truth["actions"][..., 1] > .5)
    action = np.where(allowed, probability[..., 0], -np.inf).argmax(-1)[None, None]
    exact = selected(truth["probability"], action[0, 0])[None, None]
    actual = selected(truth["outcome"], action[0, 0])[None, None]
    return choice_curve(exact, actual, action, cfg["lambda"], "H")[0]


def analyze_grammar(path, cfg, stat):
    runs, records = archived(path)
    outputs, all_error = {}, {}
    for regime in BRANCHES:
        truth = read_npz(path/f"truth-{regime}.npz")
        q = truth["probability"][..., 1]
        y = truth["outcome"][..., 1]
        mask = truth["protected"]
        by_episode = mask.any(-1)
        independent = truth["independent_probability"]
        outputs[regime] = {"independence_oracle_KL": avg(bern_kl(q, independent[..., 1])),
                           "exact_policy": grammar_reference(truth, truth["probability"], cfg),
                           "independence_policy": grammar_reference(truth, independent, cfg)}
        for model in ("G0", "G2", "G4"):
            key = f"{model}_{regime}"
            p = np.stack([r[f"{key}_forecast"] for r in runs])
            error = bern_kl(q, p[..., 1])
            all_error[regime, model] = error[:, -1].mean(-1)
            probs, factual, action = by_action(runs, key+"_choice", truth)
            exact = np.stack([r[f"{key}_ordinary_truth"] for r in runs])
            realized = np.stack([r[f"{key}_ordinary_factual"] for r in runs])
            actual_h = np.stack([r[f"{key}_ordinary_pre_H"] for r in runs])
            stat_curve = error.mean(axis=(0, 2, 3))
            outputs[regime][model] = {
                "H_KL": stat_curve.tolist(), "terminal_ECE": avg([calibration(y, q, t)["observed_ece"] for t in p[:, -1, ..., 1]]),
                "protected_KL": ((error*mask).sum(-1)[..., by_episode]/mask.sum(-1)[by_episode]).mean(axis=(0, 2)).tolist(),
                "prequential_H": proper(realized[..., 1], actual_h).mean(axis=(0, 2)).tolist(),
                "cumulative_prequential_H_per_fit": avg(proper(realized[..., 1], actual_h).sum(axis=(1, 2))),
                "subsequent_cumulative_H": int(realized[..., 1].sum()), "subsequent_cumulative_harm": int(realized[..., 3].sum()),
                "subsequent_selected_H": avg(exact[..., 1]), "subsequent_utility": avg(exact[..., 0]-exact[..., 3]),
                "common_policy": choice_curve(probs, factual, action, cfg["lambda"], "H"),
                "verified_new_labels_per_fit": int(realized.shape[1]*realized.shape[2]),
                "optimizer_steps": records[0]["terminal"][key]["updates"], "parameters": records[0]["terminal"][key]["parameters"],
            }
        outputs[regime]["exploratory_G2_minus_G4"] = estimate_difference(all_error[regime,"G2"]-all_error[regime,"G4"], stat)
    truth = read_npz(path/"truth-dependent.npz")
    q, wrong = truth["probability"][...,1], truth["independent_probability"][...,1]
    i, j = np.unravel_index(abs(q-wrong).argmax(), q.shape)
    example = {"context": int(i), "action": int(j), "true_dependent_H": float(q[i,j]),
               "independence_oracle_H": float(wrong[i,j]), "G2_final_forecast_pair0": float(runs[0]["G2_dependent_forecast"][-1,i,j,1])}
    return {"panels": outputs, "dependent_example": example, "resources": cost_resources(records)}, all_error


def run(root, stage):
    clock, cpu = time.perf_counter(), time.process_time()
    cfg = read_json(root/"main"/stage/"protocol.json")["configuration"]
    check = cfg["seeds"][stage]["pairs"]
    for study in ("main", "measurement", "shifts", "grammar"):
        for i in range(check):
            p = root/study/stage
            if not (p/f"run-{i}.json").exists() or not (p/f"run-{i}.npz").exists():
                raise FileNotFoundError(f"incomplete pair {i} in {p}")
    stat = {**cfg["statistics"], "seed": cfg["seeds"]["inference"]}
    main, risk, error = analyze_main(root/"main"/stage, cfg["online"], stat)
    measurement, e = analyze_measurement(root/"measurement"/stage, cfg["online"], stat)
    shifts = analyze_shifts(root/"shifts"/stage, cfg["online"], stat)
    grammar, g = analyze_grammar(root/"grammar"/stage, cfg["online"], stat)
    defaults = {"same_proxy_endogenous": {"left": "end_O2", "right": "end_O1"},
                "latent_endogenous_vs_shared": {"left": "end_O5", "right": "shared_O5"},
                "controlled_evaluation_no_overlap": {"left": "M4", "right": "M1"},
                "compositional_training": {"left": "G2", "right": "G4", "panel": "composition"}}
    frozen = cfg["freeze"] if stage == "prospective" else defaults
    proxy, latent, acquisition, rules = (frozen[k] for k in defaults)
    primary = adjust_family({
        "same_proxy_endogenous": estimate_difference(risk[proxy["left"]]-risk[proxy["right"]], stat),
        "latent_endogenous_vs_shared": estimate_difference((error[latent["left"]][:,-1]-error[latent["right"]][:,-1]).mean(-1), stat),
        "controlled_evaluation_no_overlap": estimate_difference(e[acquisition["left"]]-e[acquisition["right"]], stat),
        "compositional_training": estimate_difference(g[rules["panel"], rules["left"]]-g[rules["panel"], rules["right"]], stat),
    })
    report = {"stage": stage, "main": main, "measurement": measurement, "shifts": shifts, "grammar": grammar,
              "primary" if stage == "prospective" else "descriptive_pilot": primary, "analysis_resources": metadata(clock, cpu)}
    atomic_write_json(root/("statistics.json" if stage == "prospective" else "development_summary.json"), report)
    if stage == "prospective":
        atomic_write_json(root/"failure_cases.json", {"endogenous_forecast": main["examples"]["endogenous_forecast"],
                          "blocked_family": measurement["example"], "detector_drift": shifts["example"],
                          "dependent_atoms": grammar["dependent_example"]})
    for name, value in primary.items():
        print(name, f"{value['effect']:+.5f}", value["ci95"], value["holm_p"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root, args.stage)
