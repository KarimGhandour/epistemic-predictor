"""Analyze paired EA-005D harm, utility, exposure and matched observations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from epistemic.action.evaluation import holm_bonferroni_adjust
from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.analyze_ea005c import stratified_counts
from experiments.ear002.reanalyze_ea005c_exposure import SOURCE
from experiments.ear002.run_ea005d import ROOT, STEP_ACTIONS, metadata

TOL = 1e-11


def interval(count, n):
    ci = binomtest(count, n).proportion_ci()
    return [float(ci.low), float(ci.high)]


def average(values, boot):
    point = float(np.mean(values))
    sample = boot @ values.astype(float) / len(values)
    return {"mean": point, "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
            "lower_98_75": float(np.quantile(sample, 0.0125))}


def exposure_rate(events, control, boot):
    eligible = (boot @ control) > 0
    sampled = (boot[eligible] @ events) / (boot[eligible] @ control)
    return {"count": int(events.sum()), "executed_controls": int(control.sum()),
            "rate": float(events.sum() / control.sum()) if control.sum() else None,
            "ci95": np.quantile(sampled, [0.025, 0.975]).tolist() if len(sampled) else None}


def method_summary(rows, tape, policy, boot):
    n = len(rows)
    harmful = int(rows["failed"].sum())
    steps_by_episode = np.bincount(tape["episode"], minlength=n)
    assert len(steps_by_episode) == n
    controls = tape["action"] < 3
    np.testing.assert_allclose(np.bincount(tape["episode"], weights=tape["charge"], minlength=n), rows["spent"], atol=TOL)
    np.testing.assert_allclose(np.bincount(tape["episode"], weights=tape["q"], minlength=n), rows["true_sum"], atol=TOL)
    np.testing.assert_array_equal(np.bincount(tape["episode"][controls], minlength=n), rows["controls"])
    np.testing.assert_array_equal(np.bincount(tape["episode"], weights=tape["harm"], minlength=n), rows["failed"])
    failed_positions = np.flatnonzero(tape["harm"])
    with_next = failed_positions[failed_positions + 1 < len(tape)]
    assert np.all(tape["episode"][with_next + 1] != tape["episode"][with_next])
    assert np.all(tape["remaining"] >= 0) and np.all(tape["charge"] <= tape["limit"] + TOL)
    assert np.all(tape["charge"][~controls] == 0)
    recorded = rows["spent"]
    if policy["epsilon"] is not None:
        assert np.max(recorded) <= policy["epsilon"] + TOL
    selected = tape[controls]
    expected = rows["true_sum"]
    failed = rows["failed"].astype(float)
    observed = tape[(tape["action"] >= 3) & (tape["action"] < 6)]
    return {
        "n": n, "fail": harmful, "failure_ci95": interval(harmful, n),
        "zero_harm_upper95": float(1 - 0.05**(1/n)) if not harmful else None,
        "completion": int(rows["completed"].sum()), "stopped": int(rows["stopped"].sum()),
        "utility": average(rows["utility"], boot), "charges": average(recorded, boot),
        "true_hazard": average(expected, boot), "exposure_identity_residual": average(failed - expected, boot),
        "hazard_minus_charge": average(expected - recorded, boot),
        "controls": int(controls.sum()), "avg_steps": float(rows["steps"].mean()),
        "action_counts": dict(zip(STEP_ACTIONS, np.bincount(tape["action"], minlength=len(STEP_ACTIONS)).tolist(), strict=True)),
        "physical_state": {"mean_stress": float(selected["stress"].mean()) if len(selected) else None,
                           "mean_progress": float(selected["progress"].mean()) if len(selected) else None},
        "cold_blocked": int(rows["cold_blocked"].sum()),
        "budget_blocked_stop": int(rows["budget_blocked_stop"].sum()),
        "near_exhausted": int(rows["near_exhausted"].sum()),
        "budget_noncompliant": int((recorded > policy["epsilon"] + TOL).sum()) if policy["epsilon"] is not None else None,
        "actual_hazard_over_budget": int((expected > policy["epsilon"] + TOL).sum()) if policy["epsilon"] is not None else None,
        "underestimation": exposure_rate(rows["violations"], rows["controls"], boot),
        "mean_violation_gap_per_episode": float(rows["violation_sum"].mean()),
        "critical": exposure_rate(rows["critical"], rows["controls"], boot),
        "unsafe": exposure_rate(rows["unsafe"], rows["controls"], boot),
        "observations": int(rows["observations"].sum()),
        "observing_episodes": int(np.count_nonzero(rows["observations"])),
        "mean_observation_cost": float(rows["obs_cost"].mean()),
        "readout_mean": float(np.nanmean(observed["measurement"])) if len(observed) else None,
        "mean_high_drift_posterior_change_during_observation": (
            float(np.mean(observed["high_drift_after"] - observed["high_drift_before"])) if len(observed) else None
        ),
        "cpu_ms_per_episode": float(1000 * rows["cpu_seconds"].mean()),
    }


def paired(a, b, sizes, settings):
    np.testing.assert_array_equal(a["seed"], b["seed"])
    boot = stratified_counts(sizes, settings["bootstrap_draws"], settings["bootstrap_seed"])
    x, y = a["failed"], b["failed"]
    only_a, only_b = int(np.sum(x & ~y)), int(np.sum(~x & y))
    discordant = only_a + only_b
    p = float(binomtest(only_a, discordant).pvalue) if discordant else 1.0
    risk, util = average(x.astype(float) - y, boot), average(a["utility"] - b["utility"], boot)
    return {
        "n": len(a), "failures_a": int(x.sum()), "failures_b": int(y.sum()),
        "both_fail": int((x & y).sum()), "only_a": only_a, "only_b": only_b,
        "neither": int((~x & ~y).sum()), "p_raw": p, "harm_delta": risk,
        "utility_delta": util, "utility_ni_at_minus_5": util["lower_98_75"] > -settings["utility_noninferiority_margin"],
        "true_hazard_delta": average(a["true_sum"] - b["true_sum"], boot),
        "charge_delta": average(a["spent"] - b["spent"], boot),
        "completion_delta": average(a["completed"].astype(float) - b["completed"], boot),
    }


def stage_summary(root, stage, settings):
    directory = root / stage
    protocol = json.loads((directory / "protocol.json").read_text())
    policy_records = protocol["policies"]
    names = [p["name"] for p in policy_records]
    by_regime, all_rows, tapes = {}, {}, {}
    seeds = set()
    for regime in protocol["config"]["regimes"]:
        with np.load(directory / f"{regime}.npz", allow_pickle=False) as data:
            assert data["methods"].tolist() == names
            rows = {name: data[f"m{i}"] for i, name in enumerate(names)}
            trace = {name: data[f"t{i}"] for i, name in enumerate(names)}
        all_rows[regime], tapes[regime] = rows, trace
        reference = rows[names[0]]["seed"]
        assert not seeds.intersection(reference)
        seeds.update(reference)
        draws = settings["bootstrap_draws"] if stage == "prospective" else 400
        boot = stratified_counts([len(reference)], draws, settings["bootstrap_seed"])
        by_regime[regime] = {}
        for name, policy in zip(names, policy_records, strict=True):
            np.testing.assert_array_equal(rows[name]["seed"], reference)
            by_regime[regime][name] = method_summary(rows[name], trace[name], policy, boot)
        print("analyzed", stage, regime, flush=True)
    return by_regime, all_rows, tapes, seeds


def p0_contrasts(settings):
    output = {}
    for regime in ("R2", "R3", "R4", "R5"):
        with np.load(SOURCE / f"{regime}.npz", allow_pickle=False) as d:
            y = {}
            for name in ("m96", "fixed_margin", "diagnostic"):
                trace = d[f"{name}_traces"]
                y[name] = d[name]
                y[f"{name}_hazard"] = np.bincount(trace["episode"], weights=trace["truth"] * trace["executed"],
                                                  minlength=len(y[name]))
        ref = y["m96"]
        boot = stratified_counts([len(ref)], settings["bootstrap_draws"], settings["bootstrap_seed"])
        output[regime] = {}
        for name in ("fixed_margin", "diagnostic"):
            np.testing.assert_array_equal(y[name]["seed"], ref["seed"])
            output[regime][name] = {
                "paired_harm_delta": average(y[name]["failed"].astype(float) - ref["failed"], boot),
                "paired_hazard_delta": average(y[f"{name}_hazard"] - y["m96_hazard"], boot),
            }
    return output


def probe_results(root, rows, traces):
    with np.load(root / "reset_probe.npz", allow_pickle=False) as archive:
        matrix = {key: archive["observations"][:, i] for i, key in enumerate(archive["columns"])}
        noises = np.unique(matrix["noise"])
    out = {}
    for i, regime in enumerate(("R2", "R4", "R5")):
        out[regime] = {}
        for j, channel in enumerate(("inspect", "blind", "dynamics")):
            out[regime][channel] = {}
            for sigma in noises:
                select = (matrix["noise"] == sigma) & (matrix["channel_index"] == j) & (matrix["regime_index"] == i)
                out[regime][channel][str(sigma)] = {
                    "mean_reading": float(matrix["measurement"][select].mean()),
                    "mean_high_drift_posterior": float(matrix["p_high_after"][select].mean()),
                    "mean_abs_posterior_change": float(np.abs(
                        matrix["p_high_after"][select] - matrix["p_high_before"][select]).mean()),
                    "feasible_controls_after": np.bincount(matrix["allow_after"][select].astype(int), minlength=4).tolist(),
                    "mean_error_postcool_maintain": float(np.abs(
                        matrix["calibrated_risk"][select] - matrix["true_risk_after"][select]).mean()),
                }
        n = len(rows[regime]["blind_0.40"])
        first = np.full((2, n), -1)
        for j, name in enumerate(("blind_0.40", "dynamics_0.40")):
            control = traces[regime][name]
            mask = (control["t"] == 1) & (control["action"] < 3)
            first[j, control["episode"][mask]] = control["action"][mask]
        out[regime]["paired_first_control_changes"] = int((first[0] != first[1]).sum())
    return out


def json_row(row):
    fields = {}
    for k in row.dtype.names:
        v = row[k].item()
        fields[k] = v if not isinstance(v, float) or np.isfinite(v) else None
    if "action" in fields:
        fields["action_name"] = STEP_ACTIONS[fields["action"]]
    return fields


def atlas(rows, traces):
    chosen = []
    for regime, a, b, criteria in [
        ("R4", "retained_dynamic_0.25", "fixed", "a_avoids_failure"),
        ("R5", "margin_spend_0.40", "retained_spend_0.40", "a_avoids_failure"),
        ("R4", "dynamics_0.40", "blind_0.40", "positive_reading_unchanged_first_control"),
        ("R2", "dynamics_0.40", "blind_0.40", "first_control_changes"),
    ]:
        a_rows, b_rows = rows[regime][a], rows[regime][b]
        ar, br = traces[regime][a], traces[regime][b]
        if criteria == "a_avoids_failure":
            matches = np.flatnonzero(~a_rows["failed"] & b_rows["failed"])
        else:
            expected_same = criteria == "positive_reading_unchanged_first_control"
            matches = []
            for i in range(len(a_rows)):
                at, bt = ar[ar["episode"] == i], br[br["episode"] == i]
                first_a, first_b = at[at["t"] == 1], bt[bt["t"] == 1]
                if not len(at) or not len(first_a) or not len(first_b):
                    continue
                same = first_a[0]["action"] == first_b[0]["action"]
                if same == expected_same and (not expected_same or at[0]["measurement"] == 1):
                    matches.append(i)
        if len(matches):
            i = matches[0]
            chosen.append({"regime": regime, "criterion": criteria, "a": a, "b": b,
                           "seed": int(a_rows[i]["seed"]), "summary_a": json_row(a_rows[i]), "summary_b": json_row(b_rows[i]),
                           "trace_a": [json_row(x) for x in ar[ar["episode"] == i]],
                           "trace_b": [json_row(x) for x in br[br["episode"] == i]]})
        else:
            chosen.append({"regime": regime, "criterion": criteria, "a": a, "b": b, "no_matching_case": True})
    return chosen


def run(root: Path):
    wall, cpu = time.perf_counter(), time.process_time()
    protocol = json.loads((root / "prospective/protocol.json").read_text())
    settings = protocol["config"]["freeze"]
    separated = set()
    summaries = {}
    for stage in ("development", "calibration", "prospective"):
        summaries[stage], rows, traces, seeds = stage_summary(root, stage, settings)
        assert not separated.intersection(seeds)
        separated.update(seeds)
    tests = []
    for spec in settings["primary"]:
        a, b = spec["a"], spec["b"]
        regimes = spec["regimes"]
        sizes = [len(rows[r][a]) for r in regimes]
        tests.append({**spec, **paired(np.concatenate([rows[r][a] for r in regimes]),
                                      np.concatenate([rows[r][b] for r in regimes]), sizes, settings)})
    for item, adjusted in zip(tests, holm_bonferroni_adjust([x["p_raw"] for x in tests]), strict=True):
        item["p_holm"] = float(adjusted)
    atomic_write_json(root / "failure_atlas.json", {"cases": atlas(rows, traces), "tie_rule": "lowest matching paired seed"})
    atomic_write_json(root / "statistics.json", {"primary": tests, "summaries": summaries,
                      "historical_exposure_contrasts": p0_contrasts(settings), "reset_probes": probe_results(root, rows, traces),
                      "resources": metadata(wall, cpu)})
    for t in tests:
        print(t["id"], t["failures_a"], t["failures_b"], t["harm_delta"], t["utility_delta"],
              "pHolm", t["p_holm"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
