"""Check NEON-0022 against the pinned CHECK_08 records. Does not fetch, update or train."""

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from experiments.epistemic2.features import digest
from experiments.epistemic2.reconcile import ADAPTER, PARTNER, RESULTS, cases, membership, verified
from experiments.epistemic2.storage import put

REVIEW = "e1876ff6ea04b6ae4bccf301d0034c880e6e8d26"
SHA = "839222b57fdf246305ffe23be7b5643e42eca95ddbd6a34b9540c94c7e76739c"
PACKAGE = Path("experiments/radar010_epistemic2")


def tiny(root):
    # Re-use only the same previously reviewed and byte-checked generator as reconcile.cases.
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder) / "lh001_checked_worlds"
        d.mkdir()
        for name in ("__init__.py", "posterior_oracle.py", "worlds.py"):
            (d / name).write_bytes((root / PACKAGE / name).read_bytes())
        sys.path.insert(0, folder)
        try:
            s = importlib.import_module(d.name + ".worlds").build_epistemic_worlds_suite()
        finally:
            sys.path.remove(folder)
            for k in list(sys.modules):
                if k == d.name or k.startswith(d.name + "."):
                    sys.modules.pop(k)
    train, dev = (np.array([w.p_star for w in s[k]]) for k in ("train", "locked_test_numerical"))
    seen = {tuple(t) for t in train.round(12)}
    repeated = np.array([tuple(v) in seen for v in dev.round(12)])
    loss = np.abs(dev - train.mean(0)).sum(1) / 2
    return dict(
        train=len(train),
        n=len(dev),
        repeated_targets=int(repeated.sum()),
        new_targets=int((~repeated).sum()),
        train_mean_const_tv_all102=loss.mean(),
        train_mean_const_tv_new39=loss[~repeated].mean(),
        train_mean_const_tv_rep63=loss[repeated].mean(),
    )


def off_diagonal(p, q, keep):
    """Rows are targets, columns forecasts. Report both possible subset conventions."""
    tv = np.abs(p[:, None] - q[None, :]).sum(2) / 2
    fkl = (p * np.log(p)).sum(1)[:, None] - p @ np.log(q).T
    idx = ~np.eye(len(p), dtype=bool)
    return dict(
        aligned_tv=tv.diagonal()[keep].mean(),
        within_tv=tv[idx & keep[None, :] & keep[:, None]].mean(),
        fixed_target_tv=tv[idx & keep[:, None]].mean(),
        fixed_target_fkl=fkl[idx & keep[:, None]].mean(),
        fixed_forecast_tv=tv[idx & keep[None, :]].mean(),
        fixed_forecast_fkl=fkl[idx & keep[None, :]].mean(),
    )


def run(root, review, replay=None):
    if not __debug__:
        raise ValueError("assertions required")
    old = verified(root)
    manifest = review / RESULTS / "SHA256_INVENTORY.txt"
    assert digest(manifest) == SHA
    new = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split(None, 1)
        assert name not in new and digest(review / name) == sha
        new[name] = sha
    assert len(new) == 54
    common = sorted(k for k in old if new.get(k) == old[k])
    for k in (
        "training_metrics.jsonl",
        "pretrained_smollm2_results.json",
        "tiny_and_math_results.json",
        ADAPTER,
    ):
        assert str(RESULTS / k) in common
    assert all(
        str(PACKAGE / k) in common
        for k in (
            "worlds.py",
            "posterior_oracle.py",
            "pretrained_adapter.py",
            "objectives.py",
            "trainer.py",
        )
    )
    rec = json.loads((review / RESULTS / "astra_reconciliation_audit.json").read_text())
    gates = json.loads((review / RESULTS / "success_gates.json").read_text())["gates"]
    subset = rec["smollm2_eval_posterior_equivalence"]
    worlds = cases(root)
    seen = membership(worlds)["numerical"]
    ids = list(seen)
    assert subset["genuinely_new_ids"] == [k for k in ids if not seen[k]]
    assert subset["repeated_target_ids"] == [k for k in ids if seen[k]]
    assert all(v in seen[k] for k, v in subset["matched_train_ids"].items())
    masks = dict(
        all_12=np.ones(12, bool),
        new_8=np.array([not seen[k] for k in ids]),
        repeated_4=np.array([bool(seen[k]) for k in ids]),
    )
    train = np.mean([w.p_star for w in worlds["train"]], axis=0)
    p = np.array([w.p_star for w in worlds["numerical"]])
    scores = json.loads((root / RESULTS / "pretrained_smollm2_results.json").read_text())[
        "R10_CHECK_08"
    ]["arms"]
    assert scores.keys() == subset["arms_split_performance"].keys()
    diffs = []
    for arm, armdata in scores.items():
        rows = armdata["per_context_final"]
        assert [r["world_id"] for r in rows] == ids
        for group, keep in masks.items():
            ref = subset["arms_split_performance"][arm][group]
            assert keep.sum() == ref["n"]
            for key, item in (("tv_mean", "tv"), ("fkl_mean", "forward_kl"), ("risk_mae", None)):
                values = np.array(
                    [r[item] if item else abs(r["pred_risk"] - r["true_risk"]) for r in rows]
                )
                diffs.append(abs(values[keep].mean() - ref[key]))
    assert max(diffs) < 1.51e-5
    tiny_stats = tiny(root)
    ref = rec["tinylm_posterior_equivalence_and_train_mean"]["r10_check_04_102_worlds"]
    for k, v in ref.items():
        np.testing.assert_allclose(tiny_stats[k], v, atol=5.1e-6, rtol=0)
    peer_stats = rec["smollm2_context_alignment_diagnostic_saved_checkpoint"]
    replay_rows = None
    if replay:
        replay_rows = json.loads(replay.read_text())
        assert replay_rows["pass_checks"] and replay_rows["partner"] == PARTNER
        assert replay_rows["adapter_sha256"] == old[str(RESULTS / ADAPTER)]
    comparison = {}
    for label, group in (("all12", "all_12"), ("new8", "new_8"), ("rep4", "repeated_4")):
        keep = masks[group]
        const = abs(p[keep] - train).sum(1).mean() / 2
        fkl = (p[keep] * np.log(p[keep] / train)).sum(1).mean()
        for arm in ("frozen", "devgrad_hellinger"):
            tag = arm + "_" + label
            if tag not in peer_stats:
                continue
            pr = peer_stats[tag]
            np.testing.assert_allclose(
                [const, fkl],
                [pr["train_mean_const_tv"], pr["train_mean_const_fkl"]],
                atol=5.1e-6,
                rtol=0,
            )
            aligned = pr["aligned_tv"]
            np.testing.assert_allclose(
                aligned,
                subset["arms_split_performance"][arm][group]["tv_mean"],
                atol=1.01e-5,
                rtol=0,
            )
            gain = pr["reassigned_across_all12_tv"] - aligned
            assert abs(gain + pr["aligned_minus_reassigned_tv"]) < 1.01e-5
            n = int(keep.sum())
            result = dict(
                aligned=aligned,
                train_mean=const,
                train_mean_fkl=fkl,
                within_pairs=n * (n - 1),
                across_pairs=n * 11,
                within_tv_reported=pr["reassigned_within_subset_tv"],
                across_tv_reported=pr["reassigned_across_all12_tv"],
                gain_within=pr["reassigned_within_subset_tv"] - aligned,
                gain_across=gain,
            )
            if replay_rows:
                panel = replay_rows["runs"][arm]["numerical"]
                assert panel["ids"] == ids
                score = off_diagonal(p, np.exp(panel["logq"]), keep)
                for key in ("aligned_tv", "within_tv"):
                    target = pr[
                        "aligned_tv" if key == "aligned_tv" else "reassigned_within_subset_tv"
                    ]
                    assert abs(score[key] - target) < 1e-4
                result["replayed"] = score
                result["compatible_conventions"] = [
                    k
                    for k in ("fixed_target", "fixed_forecast")
                    if all(
                        abs(score[k + "_" + term] - pr["reassigned_across_all12_" + term]) < 1e-4
                        for term in ("tv", "fkl")
                    )
                ]
                assert result["compatible_conventions"]
            comparison[tag] = result
    for k in ("aligned", "across_tv_reported", "train_mean"):
        a, b, c = (comparison["devgrad_hellinger_" + j][k] for j in ("all12", "new8", "rep4"))
        assert abs(a - (2 * b + c) / 3) < 1.01e-5
    return dict(
        peer=REVIEW,
        inventory_sha256=SHA,
        files=len(new),
        previous=PARTNER,
        unchanged_hashes=len(common),
        adapter_sha256=old[str(RESULTS / ADAPTER)],
        checked_group_metrics=len(diffs),
        max_abs_group_error=max(diffs),
        tiny=tiny_stats,
        gate_c=gates["Gate_C_Pretrained_Model_Integration"]["status"],
        reassignment=comparison,
        replayed=bool(replay_rows),
        scope=(
            "Same trained fits. The subset split denotes simulator posterior matches, including when partitioning RTB, "
            "which uses another target. Reassignments use rounded partner aggregates unless replayed. "
            "Only the training controls, memberships, group summaries and bookkeeping can be checked from these archives."
        ),
    )


if __name__ == "__main__":
    app = argparse.ArgumentParser()
    app.add_argument("original", type=Path)
    app.add_argument("review", type=Path)
    app.add_argument("out", type=Path)
    app.add_argument("--replay", type=Path)
    a = app.parse_args()
    put(a.out, run(a.original, a.review, a.replay))
