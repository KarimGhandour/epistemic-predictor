"""Reconcile the archived EA-006 supervision and computation budgets."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_learning import empirical_channels
from epistemic.ear002.instruction_world import (
    UNKNOWN,
    EpistemicInstructionWorld,
    audited_view,
    stable_digest,
)
from experiments.ear002.analyze_ea006 import bern_kl
from experiments.ear002.run_ea005c import metadata

SOURCE = Path("results/EAR-002/ea006")
OUTPUT = Path("results/EAR-002/ea006d/p0.json")
METHODS = ("A0", "A1", "A2", "A3", "A4", "C3_audits", "C2_verified_reward", "C4_detector_context",
           "A4_estimated", "A4_partial", "A4_wrong", "C6_blind_aux", "C7_shuffled", "C3_selective",
           "C3_selective_ipw", "C8_linear_latent", "C8_linear_audit", "C5_perfect", "A1_perfect", "A4_isolated")


def audit_draws(arm, n, audits, batch):
    """Reconstruct the trainer's with-replacement draws using the recorded seed."""
    rng = torch.Generator().manual_seed(arm["init_seed"] + 977)
    train = torch.arange(n)
    train = train[train % 8 != 0]
    audited = torch.from_numpy(np.isin(np.arange(n), audits))
    contains = 0
    for _ in range(arm["optimizer_steps"]):
        base_ids = train[torch.randint(len(train), (batch,), generator=rng)]
        contains += int(audited[base_ids].sum())
        extra = arm["audit_extra_examples_per_batch"]
        if extra:
            torch.randint(int(audited[train].sum()), (extra,), generator=rng)
    return contains


def audit():
    import time

    wall, cpu = time.perf_counter(), time.process_time()
    q = np.load(SOURCE / "prospective/main/truth.npz", allow_pickle=False)["probability"][..., 1]
    protocol = json.loads((SOURCE / "prospective/protocol.json").read_text())["configuration"]
    arms = {m: [] for m in METHODS}
    archived_kl = {m: [] for m in ("A4", "C3_audits", "A4_estimated", "A4_partial", "A4_wrong", "C6_blind_aux", "C7_shuffled")}
    alias_check = None
    for index, path in enumerate(sorted((SOURCE / "prospective").glob("training-*.json"))):
        d = json.loads(path.read_text())
        logged, truth = EpistemicInstructionWorld().sample(d["data_seed"], protocol["blocks"]["prospective"]["rows"])
        view = audited_view(logged, truth, .05)
        matched = stable_digest(view.rows, view.violation)
        assert all(r["audit_sha256"] == matched for r in d["methods"] if r["method"] in {"A4", "C3_audits", "A4_estimated", "A4_partial"})
        assert d["A4_predictor_hashes"] == d["A5_predictor_hashes"]
        with np.load(SOURCE / f"prospective/main/predictions-{index}.npz", allow_pickle=False) as raw:
            names = raw["methods"].tolist()
            for m in archived_kl:
                archived_kl[m].append(float(bern_kl(q, raw[f"p{names.index(m)}"][..., 1]).mean()))
        for arm in d["methods"]:
            name = arm["method"]
            selected = audited_view(logged, truth, arm["spec"]["fraction"], arm["spec"]["selective"])
            arms[name].append({"replicate": index, "parameters": arm["parameters"], "steps": arm["optimizer_steps"],
                               "logged_rows": arm["logged_rows"], "labels_acquired": arm["audit_labels"],
                               "validation_labels": arm["validation_audits"],
                               "training_labels": arm["audit_labels"] - arm["validation_audits"],
                               "base_draws": arm["processed_examples"],
                               "extra_audit_draws": arm["audit_extra_examples_per_batch"] * arm["optimizer_steps"],
                               "cpu_seconds": arm["cpu_seconds"],
                               "base_draws_with_audit_label": audit_draws(arm, len(logged.action), selected.rows, protocol["learning"]["batch"])
                               if name in {"A4", "C3_audits", "A4_estimated", "A4_partial"} else None})
        if alias_check is None:
            y = np.column_stack((logged.detector, logged.auxiliary))
            lab = np.full(len(y), UNKNOWN)
            lab[view.rows] = view.violation
            rows = np.arange(len(y)) % 8 != 0
            shape = (len(y), 2, 3)
            values = [empirical_channels(logged.executed_features, y, lab, rows, np.full(shape, f)) for f in (.05, .95)]
            alias_check = bool(np.array_equal(*values))
            assert alias_check
    combos = []
    for panel in ("main", "instruction_shift"):
        with np.load(SOURCE / f"prospective/{panel}/truth.npz", allow_pickle=False) as d:
            counts = Counter(map(tuple, d["context"][:, 0, 3:5].astype(int).tolist()))
            combos.append({f"{int(a)}{int(b)}": count for (a, b), count in sorted(counts.items())})
    cases = [("development", 512), ("calibration", 768), ("audit", 768), ("alias", 768), ("scaling", 640)]
    label_cohorts = {"development": [4200], "calibration": [], "audit": [10000],
                     "alias": [10000, 10000], "scaling": [50, 400, 1000]}
    stages = {}
    for stage, episodes in cases:
        rows = [json.loads(p.read_text()) for p in sorted((SOURCE / stage).glob("training-*.json"))]
        records = [fit for r in rows for fit in r["methods"]]
        stages[stage] = {"replicates": len(rows), "episodes_per_panel": episodes,
                         "unique_training_pairs": [r.get("data_seed") for r in rows],
                         "fit_records": len(records), "new_fit_updates": sum(f["new_steps"] for f in records),
                         "label_access_summed_over_fits_not_independent": sum(f["audit_labels"] for f in records),
                         "unique_label_cohorts_per_training_pair": label_cohorts[stage],
                         "unique_label_acquisitions": len(rows)*sum(label_cohorts[stage])}
    notebook = Path("notebooks/EA006_Predictive_Learning_Colab.ipynb")
    source = "".join("".join(c["source"]) for c in json.loads(notebook.read_text())["cells"])
    assert "ec3fdbb3b91a3e7e2f0b9ad32385508e3bd88471" in source
    atomic_write_json(OUTPUT, {
        "archived_means": {k: float(np.mean(v)) for k, v in archived_kl.items()}, "archived_kl_by_fit": archived_kl,
        "matched_label_hash_verified_all_eight": True, "budget_by_fit": arms, "other_stages": stages,
        "estimated_fallback_perturbation_invariant": alias_check,
        "estimated_calibration": "same training audits, six hand-specified cells, all fallback entries overwritten",
        "unique_prospective_training_labels_per_pair": 10000,
        "perfect_monitor_discloses_h_on_logged_rows_per_pair": 10000,
        "old_performance_selection": {"independent_contexts": 768, "outcomes": ["S", "D"], "new_audits": 0,
                                      "verification_uses_simulated_candidate_observables": True},
        "main_instruction_counts": combos[0], "held_out_instruction_counts": combos[1],
        "historical_notebook_sha256": sha256(notebook.read_bytes()).hexdigest(),
        "resources": metadata(wall, cpu),
    })
    print("Archived H KL", {k: round(float(np.mean(v)), 5) for k, v in archived_kl.items()})
    print("Training audit ranges", min(f["training_labels"] for f in arms["C3_audits"]),
          max(f["training_labels"] for f in arms["C3_audits"]))


if __name__ == "__main__":
    audit()
