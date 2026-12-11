"""Recompute EA-006D operating-grid contrasts on their original calibration."""

import time
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_utility import operating_point
from experiments.ear002.analyze_ea006d import mixture_metrics, read_json, read_npz
from experiments.ear002.ea006d_shared import estimate_difference
from experiments.ear002.run_ea005c import metadata

SOURCE = Path("results/EAR-002/ea006d/utility/prospective")
DEST = Path("results/EAR-002/ea006e/p0_operating_grid.json")
ARMS = ("P_verified_scalar", "P_verified_constrained", "R_verified_dr",
        "P_verified_mean", "P_verified_upper", "Default", "Abstain")
CONTRASTS = ((0, 1), (0, 2), (4, 3))


def reanalyze():
    started, cpu = time.perf_counter(), time.process_time()
    runs = [read_npz(p) for p in sorted(SOURCE.glob("paired-*.npz"))]
    records = [read_json(p) for p in sorted(SOURCE.glob("operating-points-*.json"))]
    assert len(runs) == len(records) == 8
    lab = read_npz(SOURCE/"calibration.npz")
    targets = np.arange(20, 59, 2) / 100
    result = {}
    for panel in ("main", "instruction_shift"):
        truth = read_npz(SOURCE/f"truth-{panel}.npz")
        cells = {}
        for target in targets:
            key = f"{target:g}"
            cells[key] = {"arms": {}, "descriptive_paired": {}}
            saved = {}
            for arm in ARMS:
                outcome, rows = [], {}
                for seed, (data, rec) in enumerate(zip(runs, records, strict=True)):
                    values = rec[arm]["calibration_grid"]
                    point = operating_point(values["utility"], target, values["risk"])
                    if not point["reachable"]:
                        continue
                    draws = np.random.default_rng(4100051+seed).random(len(truth["probability"]))
                    summary, vector = mixture_metrics(point, data[f"{panel}_actions_{arm}"],
                                                      truth["probability"], truth["outcome"], draws)
                    outcome.append(summary)
                    rows[seed] = vector
                saved[arm] = rows
                cell = cells[key]["arms"][arm] = {"supported_fits": len(outcome)}
                if outcome:
                    cell.update({m: float(np.mean([x[m] for x in outcome]))
                                 for m in ("H", "utility", "harm", "fallback", "abstention")})
            for left, right in CONTRASTS:
                a, b = ARMS[left], ARMS[right]
                ids = sorted(set(saved[a]) & set(saved[b]))
                if len(ids) != len(runs):
                    continue
                cells[key]["descriptive_paired"][f"{a}_minus_{b}"] = {
                    score: estimate_difference(np.stack([saved[a][i][score]-saved[b][i][score] for i in ids]),
                                               {"seed": 4100052, "draws": 1200})
                    for score in ("H", "utility", "harm")
                }
        result[panel] = cells
    atomic_write_json(DEST, {
        "source": str(SOURCE), "retrospective": True, "utilities": targets.tolist(),
        "calibration_contexts": len(lab["outcome"]),
        "shared_lab_candidate_label_vectors": int(np.prod(lab["outcome"].shape[:2])),
        "no_shift_recalibration": True,
        "calibration_support_by_fit": {arm: [[min(rec[arm]["calibration_grid"]["utility"]),
                                             max(rec[arm]["calibration_grid"]["utility"])] for rec in records]
                                       for arm in ARMS},
        "panels": result, "resources": metadata(started, cpu),
    })
    for name, rows in result["main"]["0.36"]["descriptive_paired"].items():
        print(name, f"H difference {rows['H']['effect']:.4f}")


if __name__ == "__main__":
    reanalyze()
