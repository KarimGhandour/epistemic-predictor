"""Regression tests for V4.0 R1-R4 confirmatory harness, Holm-Bonferroni logic, CRP-IS, and analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from experiments.confirmatory.analyze_confirmatory_v3 import (
    HOLM_FAMILY_SIZE,
    _holm_bonferroni_adjust,
    _null_centered_bootstrap_p,
    _paired_crossed_bootstrap_distribution,
    analyze_confirmatory_run,
)
from experiments.confirmatory.run_confirmatory_v3 import (
    _run_single_pool,
    compare_state_matched_device_equivalence,
    load_confirmatory_config,
)

from epistemic.oracle.latent_graph import exact_latent_provenance_batch
from epistemic.predictors.classical import ApproxPartitionBayesPredictor
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)


def test_holm_bonferroni_stepdown_exact_and_nan_safe() -> None:
    """Verify exact step-down Holm-Bonferroni adjustment, monotonicity, and NaN safety."""
    raw = {"P1": 0.004, "P3": 0.012, "P4": 0.030, "P5": 0.018, "P6": 0.200}
    adj = _holm_bonferroni_adjust(raw)
    assert abs(adj["P1"] - 0.020) < 1e-12
    assert abs(adj["P3"] - 0.048) < 1e-12
    assert abs(adj["P5"] - 0.054) < 1e-12
    assert abs(adj["P4"] - 0.060) < 1e-12
    assert abs(adj["P6"] - 0.200) < 1e-12

    adj_nan = _holm_bonferroni_adjust({"A": float("nan"), "B": 0.01})
    assert adj_nan["A"] == 1.0
    assert abs(adj_nan["B"] - 0.02) < 1e-12


def test_r1_r2_r4_bootstrap_null_centering_and_decision_regimes() -> None:
    """Verify null-centered p-values, R1 P5 four-way regimes, R2 P6 three-way regimes, and NaN rejection."""
    rng = np.random.default_rng(123)

    # Helper matching analyzer's exact R1 four-way logic on a single 8-test Holm threshold (alpha/8 = 0.00625)
    def classify_p5(mean_shift: float, noise_sd: float) -> str:
        diffs = [rng.normal(loc=mean_shift, scale=noise_sd, size=(10, 400)) for _ in range(3)]
        dist = _paired_crossed_bootstrap_distribution(diffs, n_boot=600, seed=7)
        boot = dist["pooled_boot_draws"]
        obs = dist["pooled_mean_diff"]
        p_sup = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=-0.01)
        p_ni = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=0.005)
        p_inf = _null_centered_bootstrap_p(boot, obs, direction="greater_than", null_value=0.005)
        adj = _holm_bonferroni_adjust(
            {"P1": 0.5, "P3": 0.5, "P4": 0.5, "P5_sup": p_sup, "P5_ni": p_ni, "P5_inf": p_inf, "P6_e": 0.5, "P6_r": 0.5}
        )
        if adj["P5_sup"] < 0.05 and obs < -0.01:
            return "SUPERIORITY_ESTABLISHED"
        if adj["P5_ni"] < 0.05 and obs < 0.005:
            return "NONINFERIORITY_ESTABLISHED"
        if adj["P5_inf"] < 0.05 and obs > 0.005:
            return "INFERIORITY_ESTABLISHED"
        return "INCONCLUSIVE"

    assert classify_p5(-0.040, 0.02) == "SUPERIORITY_ESTABLISHED"
    assert classify_p5(-0.002, 0.01) == "NONINFERIORITY_ESTABLISHED"
    assert classify_p5(+0.030, 0.02) == "INFERIORITY_ESTABLISHED"
    assert classify_p5(+0.004, 0.25) == "INCONCLUSIVE"

    # R4 NaN safety: NaN entry must NEVER produce a small p-value
    bad = [np.array([[0.0, np.nan], [0.0, 0.0]], dtype=np.float64)]
    bad_dist = _paired_crossed_bootstrap_distribution(bad, n_boot=100, seed=1)
    assert bad_dist["valid_statistic"] is False
    assert _null_centered_bootstrap_p(np.array([np.nan]), float("nan"), direction="less_than", null_value=-0.1) == 1.0


def test_r3_unknown_source_fallback_preserves_seen_and_no_weight_mutation() -> None:
    """Verify R3 deterministic UNK fallbacks preserve seen predictions verbatim and do not mutate emb[0]."""
    pool_s = create_source_pool("r3_t_seen", 12, seed=511, id_offset=0)
    pool_u = create_source_pool("r3_t_unseen", 12, seed=512, id_offset=500)
    tr = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=160, mode="independent", n_reports_min=6, n_reports_max=6),
        split_name="tr", seed=513, source_pool=pool_s,
    )
    ev_s = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=40, mode="independent", n_reports_min=6, n_reports_max=6),
        split_name="ev_s", seed=514, source_pool=pool_s,
    )
    ev_u = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=40, mode="independent", n_reports_min=6, n_reports_max=6),
        split_name="ev_u", seed=515, source_pool=pool_u,
    )

    m = TorchEpistemicPredictor(
        "M1_id_dropout", NeuralTrainConfig(epochs=3, batch_size=32, seed=0, source_id_dropout=0.0, device="cpu")
    ).fit(tr.observable, tr.privileged.y_true)

    p_seen_zero = m.predict_proba(ev_s.observable, unknown_source_fallback="zero")
    p_seen_mean = m.predict_proba(ev_s.observable, unknown_source_fallback="mean_embedding")
    p_seen_marg = m.predict_proba(ev_s.observable, unknown_source_fallback="marginalize_seen_embeddings")
    assert float(np.max(np.abs(p_seen_zero - p_seen_mean))) == 0.0
    assert float(np.max(np.abs(p_seen_zero - p_seen_marg))) < 1e-6

    p_unseen_marg1 = m.predict_proba(ev_u.observable, unknown_source_fallback="marginalize_seen_embeddings")
    p_unseen_marg2 = m.predict_proba(ev_u.observable, unknown_source_fallback="marginalize_seen_embeddings")
    assert float(np.max(np.abs(p_unseen_marg1 - p_unseen_marg2))) == 0.0
    assert float(np.linalg.norm(m.model.emb.weight.detach().cpu().numpy()[0])) == 0.0

    # Section 5 state-matched clone equivalence check
    eq = compare_state_matched_device_equivalence(m, ev_s.observable, "cpu")
    assert eq["state_matched_max_abs_pred_diff"] == 0.0


def test_r4_approx_partition_ess_and_exact_copy_guard() -> None:
    """Verify ApproxPartitionBayesPredictor tracks ESS, converges near O4, and handles c=1.0 safely."""
    pool = create_source_pool("r4_t_pool", 12, seed=611)
    tr = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=120, mode="dependent", n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=1, cluster_size_max=2, copy_prob_min=0.90, copy_prob_max=0.90,
            max_reports_pad=6, provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="r4_tr", seed=612, source_pool=pool,
    )
    ev = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=25, mode="dependent", n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=1, cluster_size_max=2, copy_prob_min=0.90, copy_prob_max=0.90,
            max_reports_pad=6, provenance_visibility="hidden", mask_hidden_provenance_source_ids=True,
        ),
        split_name="r4_ev", seed=613, source_pool=pool,
    )
    p_ex, _ = exact_latent_provenance_batch(ev.observable, copy_prob_prior=0.90, crp_theta=1.0)
    pred = ApproxPartitionBayesPredictor(n_samples=128, crp_theta=1.0, seed=0).fit(tr.observable, tr.privileged.y_true)
    p_hat = pred.predict_proba(ev.observable)
    assert np.all(np.isfinite(p_hat))
    assert pred.last_ess.shape == (25,)
    assert float(np.mean(pred.last_ess)) > 10.0
    assert float(np.mean(np.abs(p_hat - p_ex))) < 0.03

    # Exact-copy (c=1.0) zero-likelihood collapse guard must never raise ValueError or emit NaN
    pred._base.c_hat = 1.0
    p_exact_c = pred.predict_proba(ev.observable)
    assert np.all(np.isfinite(p_exact_c))


def test_confirmatory_v3_end_to_end_dev_smoke_and_incomplete_guard(tmp_path: Path) -> None:
    """Verify paired prediction archival, R1-R4 automated analyzer, and incomplete/NaN run blocking."""
    cfg, cfg_sha = load_confirmatory_config()
    locked_seeds = set(cfg["locked_release_guard"]["pool_seeds"])
    dev_smoke_seeds = set(cfg["dev_smoke"]["pool_seeds"])
    assert locked_seeds.isdisjoint(dev_smoke_seeds)

    run_dir = tmp_path / "smoke_run"
    _run_single_pool(
        pool_idx=0,
        pool_seed=77099,
        cfg=cfg,
        config_sha256=cfg_sha,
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
        json.dumps({
            "experiment_id": "TEST-SMOKE",
            "mode": "dev-smoke",
            "epistemic_label": "TEST",
            "config_sha256": cfg_sha,
        }) + "\n",
        encoding="utf-8",
    )

    report = analyze_confirmatory_run(run_dir, n_boot_override=50)
    assert report["holm_family_size"] == HOLM_FAMILY_SIZE
    assert len(report["primary_decision_table"]) == 6
    assert [r["test_id"] for r in report["primary_decision_table"]] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert len(report["secondary_prespecified_results"]) == 6
    p5 = next(r for r in report["primary_decision_table"] if r["test_id"] == "P5")
    assert p5["verdict"] in {
        "SUPERIORITY_ESTABLISHED",
        "NONINFERIORITY_ESTABLISHED",
        "INFERIORITY_ESTABLISHED",
        "INCONCLUSIVE",
    }
    p6 = next(r for r in report["primary_decision_table"] if r["test_id"] == "P6")
    assert p6["verdict"] in {
        "MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED",
        "MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT",
        "INCONCLUSIVE",
    }
    assert p6["pooled_unadjusted_ci_label"] == "unadjusted_marginal_95pct_NOT_simultaneous"
    assert "simultaneous_bonferroni_ci" in p6
    assert "paired_threshold_audit_by_pool" in p6
    assert "small_vis00" in report["small_world_computational_cost_table"]
    assert "small_vis00" in report["amortization_breakeven_analysis"]
    assert (run_dir / "confirmatory_analysis_report.json").exists()
    assert (run_dir / "confirmatory_decision_summary.md").exists()

    # R4 incomplete locked-run firewall: 1 pool of 3 in locked mode must BLOCK all verdicts
    (run_dir / "run_manifest.json").write_text(
        json.dumps({
            "experiment_id": "TEST-INCOMPLETE",
            "mode": "locked-confirmatory",
            "epistemic_label": "INCOMPLETE",
            "config_sha256": cfg_sha,
        }) + "\n",
        encoding="utf-8",
    )
    inc_rep = analyze_confirmatory_run(run_dir, n_boot_override=20)
    assert inc_rep["run_completeness"]["complete"] is False
    assert all(r["verdict"] == "BLOCKED_INCOMPLETE_RUN" and not r["passed"] for r in inc_rep["primary_decision_table"])
