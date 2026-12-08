"""Regression tests for confirmatory v3.0 harness, Holm-Bonferroni logic, and automated analysis."""

from __future__ import annotations

from pathlib import Path

from experiments.confirmatory.analyze_confirmatory_v3 import (
    _holm_bonferroni_adjust,
    analyze_confirmatory_run,
)
from experiments.confirmatory.run_confirmatory_v3 import (
    _run_single_pool,
    load_confirmatory_config,
)


def test_holm_bonferroni_stepdown_exact() -> None:
    """Verify exact step-down Holm-Bonferroni multiplicity adjustment and monotonicity."""
    raw = {"P1": 0.004, "P3": 0.012, "P4": 0.030, "P5": 0.018, "P6": 0.200}
    adj = _holm_bonferroni_adjust(raw)
    # Sorted order: P1 (0.004*5=0.020), P3 (0.012*4=0.048), P5 (0.018*3=0.054), P4 (0.030*2=0.060), P6 (0.200*1=0.200)
    assert abs(adj["P1"] - 0.020) < 1e-12
    assert abs(adj["P3"] - 0.048) < 1e-12
    assert abs(adj["P5"] - 0.054) < 1e-12
    assert abs(adj["P4"] - 0.060) < 1e-12
    assert abs(adj["P6"] - 0.200) < 1e-12


def test_confirmatory_v3_end_to_end_dev_smoke_and_analyzer(tmp_path: Path) -> None:
    """Verify paired prediction archival and automated zero-cherry-picking analyzer on tiny dev data."""
    cfg, cfg_sha = load_confirmatory_config()
    # Confirm locked seeds are disjoint from dev-smoke seeds
    locked_seeds = set(cfg["locked_release_guard"]["pool_seeds"])
    dev_smoke_seeds = set(cfg["dev_smoke"]["pool_seeds"])
    assert locked_seeds.isdisjoint(dev_smoke_seeds)

    run_dir = tmp_path / "smoke_run"
    _run_single_pool(
        pool_idx=0,
        pool_seed=77099,
        cfg=cfg,
        n_train=120,
        n_cal=40,
        n_eval=40,
        n_small=15,
        seeds=[0, 1],
        epochs=2,
        batch_size=64,
        device="cpu",
        pool_out_dir=run_dir / "pool_0",
        world_id_offset=700000,
        mode_tag="dev-smoke",
    )
    (run_dir / "run_manifest.json").write_text(
        '{"experiment_id": "TEST-SMOKE", "mode": "dev-smoke", '
        '"epistemic_label": "TEST", "config_sha256": "' + cfg_sha + '"}\n',
        encoding="utf-8",
    )

    report = analyze_confirmatory_run(run_dir, n_boot_override=50)
    assert len(report["primary_decision_table"]) == 6
    assert [r["test_id"] for r in report["primary_decision_table"]] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert len(report["secondary_prespecified_results"]) == 4
    p6 = next(r for r in report["primary_decision_table"] if r["test_id"] == "P6")
    assert "paired_threshold_audit_by_pool" in p6
    assert "mcnemar_median_p" in p6["paired_threshold_audit_by_pool"][0]
    assert "small_vis00" in report["small_world_computational_cost_table"]
    assert (run_dir / "confirmatory_analysis_report.json").exists()
    assert (run_dir / "confirmatory_decision_summary.md").exists()
