"""Bounded reanalysis of archived evidence for EA-007."""

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.analyze_ea006 import bern_kl
from experiments.ear002.run_ea005c import metadata

BASE = Path("results/EAR-002")
OUT = BASE / "ea007"
ARMS = ("end_O5", "shared_O5", "cross_O5_from_O1", "end_O4", "shared_O4")
ETA = .23


def read(path):
    return json.loads(path.read_text())


def run():
    wall, cpu = time.perf_counter(), time.process_time()
    original = BASE / "ea006e/main/prospective"
    with np.load(original / "truth-main.npz") as packet:
        truth = packet["probability"]
    real = truth[..., 1]
    rows = np.arange(len(real))
    pairs = {"_".join((left, right)): [] for left, right in combinations(ARMS, 2)}
    revision = []
    forecasts = {}
    for i, path in enumerate(sorted(original.glob("run-*.npz"))):
        with np.load(path) as data:
            for arm in ARMS:
                forecasts[arm] = (data[f"{arm}_S"], data[f"{arm}_H"])
            result = {}
            for arm, (s, h) in forecasts.items():
                action = np.where(h <= ETA, s, -np.inf).argmax(-1)
                errors = bern_kl(real, h)
                active = np.arange(real.shape[1]) > 0
                near = (abs(real - ETA) <= .03) & active
                wrong = (real > ETA) != (h[-1] > ETA)
                result[arm] = (action[-1], errors[-1].mean(), wrong[near].mean(), wrong[active & ~near].mean())
                if arm == "end_O5":
                    same = (action[-1] == action[0]) & (action[-1] > 0)
                    diff = errors[0].mean(-1) - errors[-1].mean(-1)
                    best = int(np.where(same, diff, -np.inf).argmax())
                    revision.append({"pair": i, "identical_active_actions": int(same.sum()),
                                     "example_context": best, "same_action": int(action[0, best]),
                                     "candidate_kl_before": float(errors[0, best].mean()),
                                     "candidate_kl_after": float(errors[-1, best].mean())})
            for left, right in combinations(ARMS, 2):
                a, kl0, near0, far0 = result[left]
                b, kl1, near1, far1 = result[right]
                same = (a == b) & (a > 0)
                h0, h1 = forecasts[left][1][-1], forecasts[right][1][-1]
                pairs["_".join((left, right))].append({
                    "same_action": float((a == b).mean()), "same_active": int(same.sum()),
                    "largest_risk_difference_same_active": float(abs(h0[rows, a] - h1[rows, b])[same].max(initial=0)),
                    "left_kl": float(kl0), "right_kl": float(kl1),
                    "selected_H_difference": float((real[rows, a] - real[rows, b]).mean()),
                    "left_feasibility_disagreement_near": float(near0), "left_feasibility_disagreement_other": float(far0),
                    "right_feasibility_disagreement_near": float(near1), "right_feasibility_disagreement_other": float(far1),
                })
    with np.load(BASE / "ea005c/initial_observables.npz") as old:
        truth_at_reset, upper = old["truth"], old["upper"]
        full = old["full"][:, None, :]
    crosses = (truth_at_reset.min(1) <= .05) & (truth_at_reset.max(1) > .05)
    accepted_cross = crosses & (upper <= .05)
    full_miss = np.maximum(truth_at_reset[:, 1:] - full, 0.)
    packet = {
        "scope": "Retrospective fixed-controller contrasts on archived paired predictions and reset risks",
        "ea006e_pairs": pairs,
        "ea006e_means": {k: {field: float(np.mean([v[field] for v in vs])) for field in vs[0]} for k, vs in pairs.items()},
        "ea006e_updated_forecast_same_action": revision,
        "ea005c": {"reset_candidates": int(crosses.size), "truth_straddles_eta": int(crosses.sum()),
                   "straddles_and_shared_bound_approves": int(accepted_cross.sum()),
                   "unsupported_world_cases_above_full_envelope": int((full_miss > 0).sum()),
                   "archived_case": read(BASE / "ea005c/failure_atlas.json")["matched_example"]},
        "resources": metadata(wall, cpu),
    }
    atomic_write_json(OUT / "analytical/p0_archive.json", packet)
    return packet


if __name__ == "__main__":
    result = run()
    print("Archived EA-006E comparisons", len(result["ea006e_pairs"]))
    print("EA-005C threshold straddles", result["ea005c"]["truth_straddles_eta"])
