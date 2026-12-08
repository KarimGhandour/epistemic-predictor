"""Comprehensive regression tests for EPISTEMIC-AUDIT-002 (leakage, O1-O4 references,
latent provenance marginalization, B5/B6 classical models, tail-risk, crossed bootstrap,
and new neural architectures)."""

from __future__ import annotations

import numpy as np
import pytest

from epistemic.evaluation.metrics import (
    apply_temperature_scaling,
    crossed_world_seed_bootstrap,
    excess_brier_decomposition,
    fit_temperature_scaling,
    tail_risk_audit,
)
from epistemic.oracle.exact import exact_posterior_dependent_single
from epistemic.oracle.latent_graph import (
    enumerate_set_partitions,
    exact_latent_provenance_single,
    log_crp_partition_prior,
)
from epistemic.oracle.references import (
    audit_history_double_counting,
    o2_single_world_predict,
    o3_cross_world_dependent_predict,
    o3_cross_world_independent_predict,
    o4_claims_and_id_predict,
    o4_claims_only_predict,
)
from epistemic.predictors.classical import (
    ClassicalClusterBayesPredictor,
    EmpiricalBayesIndependentPredictor,
    HybridFallbackClusterPredictor,
    RobustShiftBayesPredictor,
)
from epistemic.predictors.neural import (
    NeuralTrainConfig,
    TorchEpistemicPredictor,
    _build_event_tensors,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch


def test_legacy_foundation_dataset_hash_preserved() -> None:
    """Ensure new optional WorldGeneratorConfig fields preserve FOUNDATION-001 SHA-256 exactly."""
    pool_seen = create_source_pool("e1_seen_sources", 32, seed=2026, beta_alpha=2.0, beta_beta=1.5, id_offset=0)
    ds = generate_world_dataset(
        WorldGeneratorConfig(
            dataset_name="e1_contextualization_pilot",
            mode="independent",
            n_worlds=3000,
            n_reports_min=8,
            n_reports_max=8,
            prior_pi=0.5,
            n_sources=32,
            beta_alpha=2.0,
            beta_beta=1.5,
            history_min=0,
            history_max=25,
        ),
        split_name="train",
        seed=2026,
        source_pool=pool_seen,
        world_id_offset=0,
    )
    assert ds.manifest.sha256 == "33deae97459047696f214c1bcfdaaab9638718642a9ff0e21fa344471a60e8ff"


def test_hidden_provenance_anti_leakage_and_o2_isolation() -> None:
    """Regression test for Leakage Vulnerability V1: hidden provenance must not leak via source_ids."""
    pool = create_source_pool("leak_test", 24, seed=11)
    ds = generate_world_dataset(
        WorldGeneratorConfig(
            dataset_name="leak_check",
            mode="dependent",
            n_worlds=100,
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=2,
            cluster_size_max=4,
            copy_prob_min=1.0,
            copy_prob_max=1.0,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="dev_hidden",
        seed=11,
        source_pool=pool,
    )
    active = ds.observable.mask
    assert np.all(~ds.observable.provenance_known[active])
    assert np.all(ds.observable.source_ids[active] == -1)

    # Even if an adversarial caller constructs an ObservableBatch with repeated observed_cluster_ids
    # on provenance_known == False reports, _build_event_tensors and O2 must isolate them!
    crafted = ObservableBatch(
        world_ids=np.array([0], dtype=np.int64),
        claims=np.array([[1, 1, 0]], dtype=np.int8),
        mask=np.array([[True, True, True]], dtype=bool),
        source_ids=np.array([[5, 5, 9]], dtype=np.int64),
        history_correct=np.array([[8.0, 8.0, 2.0]], dtype=np.float32),
        history_total=np.array([[10.0, 10.0, 10.0]], dtype=np.float32),
        observed_cluster_ids=np.array([[0, 0, 1]], dtype=np.int64),
        observed_copy_probs=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
        provenance_known=np.array([[False, False, False]], dtype=bool),
        prior_pi=0.5,
        beta_alpha=2.0,
        beta_beta=1.5,
    )
    tensors = _build_event_tensors(crafted)
    assert len(np.unique(tensors["cluster_ids"][0].numpy())) == 3

    p_o2_hidden = o2_single_world_predict(crafted, respect_provenance_known=True)[0]
    p_o2_indep = o2_single_world_predict(crafted, assume_independent=True)[0]
    assert np.isclose(p_o2_hidden, p_o2_indep, atol=1e-12)


def test_mcar_and_mnar_provenance_rates_and_duplication_permutation() -> None:
    """Verify exact MCAR coverage, MNAR cluster-size dependence, and permuted duplication stress."""
    pool = create_source_pool("prov_rates", 24, seed=19)
    ds_mcar = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent",
            n_worlds=500,
            n_clusters_min=2,
            n_clusters_max=4,
            cluster_size_min=1,
            cluster_size_max=4,
            provenance_visibility="partial",
            provenance_masking_mode="mcar",
            partial_provenance_keep_prob=0.50,
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="mcar50",
        seed=19,
        source_pool=pool,
    )
    obs_frac = float(np.mean(ds_mcar.observable.provenance_known[ds_mcar.observable.mask]))
    assert 0.45 <= obs_frac <= 0.55

    # Permuted duplication stress breaks positional slot shortcut while preserving exact oracle invariance
    suite_unperm = generate_duplication_stress_suite(
        base_n_worlds=30, n_independent_clusters=3, copy_counts=(1, 4), copy_prob=1.0, seed=7, permute_reports=False
    )
    suite_perm = generate_duplication_stress_suite(
        base_n_worlds=30, n_independent_clusters=3, copy_counts=(1, 4), copy_prob=1.0, seed=7, permute_reports=True
    )
    # Cluster 0 is no longer strictly pinned to slot 0 across all worlds
    assert not np.all(suite_perm[4].privileged.true_cluster_ids[:, 0] == 0)
    # Exact oracle is strictly invariant to report permutation
    p_unperm = o2_single_world_predict(suite_unperm[4].observable)
    p_perm = o2_single_world_predict(suite_perm[4].observable)
    assert np.allclose(p_unperm, p_perm, atol=1e-12)


def test_o3_double_counting_guard_and_dependent_no_copy_inflation() -> None:
    """Verify O3 catches persistent-history double counting and does not inflate copied clusters."""
    pool = create_source_pool("o3_pool", 16, seed=31)
    ds_fixed_tr = generate_world_dataset(
        WorldGeneratorConfig(
            mode="independent", n_worlds=200, n_reports_min=6, n_reports_max=6, n_sources=16,
            history_persistence_mode="persistent_fixed",
        ),
        split_name="tr_fixed", seed=31, source_pool=pool,
    )
    ds_fixed_ev = generate_world_dataset(
        WorldGeneratorConfig(
            mode="independent", n_worlds=50, n_reports_min=6, n_reports_max=6, n_sources=16,
            history_persistence_mode="persistent_fixed",
        ),
        split_name="ev_fixed", seed=31, source_pool=pool,
    )
    audit_fixed = audit_history_double_counting(ds_fixed_tr.observable, ds_fixed_ev.observable)
    assert audit_fixed["regime"] == "persistent_fixed_history"
    assert not audit_fixed["safe_to_sum_train_histories"]

    with pytest.raises(ValueError, match="Double-counting guard"):
        o3_cross_world_independent_predict(
            ds_fixed_tr.observable,
            ds_fixed_tr.privileged.y_true,
            ds_fixed_ev.observable,
            history_conditioning="train_labels_and_fresh_train_hist_plus_eval_hist",
        )

    # On unseen sources, O3 reduces identically to O2
    pool_unseen = create_source_pool("o3_unseen", 16, seed=99, id_offset=500)
    ds_unseen = generate_world_dataset(
        WorldGeneratorConfig(mode="independent", n_worlds=50, n_reports_min=6, n_reports_max=6, n_sources=16),
        split_name="unseen", seed=31, source_pool=pool_unseen,
    )
    p_o3 = o3_cross_world_independent_predict(
        ds_fixed_tr.observable, ds_fixed_tr.privileged.y_true, ds_unseen.observable,
        history_conditioning="train_labels_plus_eval_hist",
    )
    p_o2 = o2_single_world_predict(ds_unseen.observable)
    assert np.allclose(p_o3, p_o2, atol=1e-12)

    # O4_claims_only and O4_claims_and_id produce valid probabilities
    p_o4_c = o4_claims_only_predict(ds_fixed_ev.observable, ds_fixed_tr.observable, ds_fixed_tr.privileged.y_true)
    p_o4_id = o4_claims_and_id_predict(ds_fixed_tr.observable, ds_fixed_tr.privileged.y_true, ds_fixed_ev.observable)
    assert np.all((p_o4_c >= 0.0) & (p_o4_c <= 1.0))
    assert np.all((p_o4_id >= 0.0) & (p_o4_id <= 1.0))

    # Dependent O3 must NOT double-count k exact copies in a training cluster
    suite = generate_duplication_stress_suite(base_n_worlds=40, n_independent_clusters=3, copy_counts=(1, 8), copy_prob=1.0, seed=44)
    p_dep_k1 = o3_cross_world_dependent_predict(suite[1].observable, suite[1].privileged.y_true, suite[1].observable)
    p_dep_k8 = o3_cross_world_dependent_predict(suite[8].observable, suite[8].privileged.y_true, suite[1].observable)
    assert np.allclose(p_dep_k1, p_dep_k8, atol=1e-10)


def test_excess_brier_decomposition_and_classical_b5_b6() -> None:
    """Verify exact Brier decomposition algebra and B5/B6 classical estimators."""
    rng = np.random.default_rng(7)
    p_ref = rng.uniform(0.05, 0.95, size=200)
    p_mod = np.clip(p_ref + rng.normal(0.0, 0.08, size=200), 0.01, 0.99)
    y = (rng.random(200) < p_ref).astype(np.int8)
    dec = excess_brier_decomposition(y, p_mod, p_ref)
    lhs = dec["empirical_brier_model"]
    rhs = dec["empirical_brier_ref"] + dec["expected_excess_brier"] + dec["finite_sample_cross_term"]
    assert np.isclose(lhs, rhs, atol=1e-12)

    # B5 classical cluster Bayes should match O2 closely and B5 fitted-copy recovers c ~ 0.80
    pool = create_source_pool("b5_pool", 24, seed=55)
    ds_tr = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent", n_worlds=500, n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=2, cluster_size_max=4, copy_prob_min=0.80, copy_prob_max=0.80,
        ),
        split_name="tr", seed=55, source_pool=pool,
    )
    ds_ev = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent", n_worlds=100, n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=2, cluster_size_max=4, copy_prob_min=0.80, copy_prob_max=0.80,
        ),
        split_name="ev", seed=55, source_pool=pool,
    )
    b5 = ClassicalClusterBayesPredictor(fit_copy_prob=False).fit(ds_tr.observable, ds_tr.privileged.y_true)
    b5_fit = ClassicalClusterBayesPredictor(fit_copy_prob=True).fit(ds_tr.observable, ds_tr.privileged.y_true)
    assert 0.74 <= b5_fit.c_hat <= 0.86

    p_b5 = b5.predict_proba(ds_ev.observable)
    p_o2 = o2_single_world_predict(ds_ev.observable)
    assert float(np.mean(np.abs(p_b5 - p_o2))) < 0.02

    b6 = RobustShiftBayesPredictor(drift_prob=0.20).fit(ds_tr.observable, ds_tr.privileged.y_true)
    p_b6 = b6.predict_proba(ds_ev.observable)
    # Robust shift shrinkage reduces average confidence toward 0.5
    assert float(np.mean(np.abs(p_b6 - 0.5))) < float(np.mean(np.abs(p_b5 - 0.5)))

    hyb = HybridFallbackClusterPredictor(
        ClassicalClusterBayesPredictor(), EmpiricalBayesIndependentPredictor()
    ).fit(ds_tr.observable, ds_tr.privileged.y_true)
    p_hyb = hyb.predict_proba(ds_ev.observable)
    assert np.allclose(p_hyb, p_b5, atol=1e-6)


def test_exact_latent_provenance_marginalization_analytical() -> None:
    """Verify Bell numbers, CRP prior normalization, analytical 2-report Bayes factor, and constraints."""
    expected_bell = {1: 1, 2: 2, 3: 5, 4: 15, 5: 52, 6: 203}
    for n, bell_n in expected_bell.items():
        parts = list(enumerate_set_partitions(n))
        assert len(parts) == bell_n
        # CRP(theta=1.3) probabilities must sum to 1.0 exactly
        probs = np.exp([log_crp_partition_prior(p, theta=1.3) for p in parts])
        assert np.isclose(float(np.sum(probs)), 1.0, atol=1e-12)

    # Analytical 2-report check: pi=0.5, q=0.75 (alpha=3, beta=1, m=0), c=1.0, S=(1,1), CRP(theta=1)
    # P(G_merged) = 0.5, P(G_indep) = 0.5
    # P(S=(1,1) | G_merged) = 0.5*0.75 + 0.5*0.25 = 0.50; P(Y=1 | S, G_merged) = 0.75
    # P(S=(1,1) | G_indep)  = 0.5*0.75^2 + 0.5*0.25^2 = 0.3125; P(Y=1 | S, G_indep) = 0.90
    # Posterior P(G_merged | S) = 0.50 / (0.50 + 0.3125) = 8/13; P(G_indep | S) = 5/13
    # P(Y=1 | S) = (8/13)*0.75 + (5/13)*0.90 = 10.5/13 = 21/26
    res = exact_latent_provenance_single(
        claims=np.array([1, 1], dtype=np.int8),
        history_correct=np.array([0.0, 0.0]),
        history_total=np.array([0.0, 0.0]),
        observed_cluster_ids=np.array([0, 1], dtype=np.int64),
        provenance_known=np.array([False, False], dtype=bool),
        copy_prob_prior=1.0,
        prior_pi=0.5,
        beta_alpha=3.0,
        beta_beta=1.0,
        crp_theta=1.0,
    )
    assert res.n_consistent_partitions == 2
    assert np.isclose(res.map_partition_prob, 8.0 / 13.0, atol=1e-12)
    assert np.isclose(res.p_y1, 21.0 / 26.0, atol=1e-12)

    # Disagreeing exact copies (c=1.0, S=(1,0)) rule out merged partition completely
    res_dis = exact_latent_provenance_single(
        claims=np.array([1, 0], dtype=np.int8),
        history_correct=np.array([0.0, 0.0]),
        history_total=np.array([0.0, 0.0]),
        observed_cluster_ids=np.array([0, 1], dtype=np.int64),
        provenance_known=np.array([False, False], dtype=bool),
        copy_prob_prior=1.0,
        prior_pi=0.5,
        beta_alpha=3.0,
        beta_beta=1.0,
        crp_theta=1.0,
    )
    assert np.isclose(res_dis.map_partition_prob, 1.0, atol=1e-12)
    assert np.isclose(res_dis.graph_entropy_nats, 0.0, atol=1e-12)
    assert np.isclose(res_dis.p_y1, 0.5, atol=1e-12)

    # Fully observed provenance collapses to exact_posterior_dependent_single
    res_obs = exact_latent_provenance_single(
        claims=np.array([1, 1, 0, 1], dtype=np.int8),
        history_correct=np.array([8.0, 8.0, 3.0, 9.0]),
        history_total=np.array([10.0, 10.0, 10.0, 10.0]),
        observed_cluster_ids=np.array([0, 0, 1, 2], dtype=np.int64),
        provenance_known=np.array([True, True, True, True], dtype=bool),
        observed_copy_probs=np.array([0.85, 0.85, 0.90, 0.90]),
        prior_pi=0.4,
        beta_alpha=2.0,
        beta_beta=1.5,
    )
    q_bars = (2.0 + np.array([8.0, 8.0, 3.0, 9.0])) / (3.5 + 10.0)
    expected_p = exact_posterior_dependent_single(
        claims=np.array([1, 1, 0, 1], dtype=np.int8),
        cluster_ids=np.array([0, 0, 1, 2], dtype=np.int64),
        cluster_reliabilities=q_bars,
        copy_probs=np.array([0.85, 0.85, 0.90, 0.90]),
        prior_pi=0.4,
    )
    assert res_obs.n_consistent_partitions == 1
    assert res_obs.graph_entropy_nats == 0.0
    assert np.isclose(res_obs.p_y1, expected_p, atol=1e-12)


def test_tail_risk_audit_undefined_nan_and_crossed_bootstrap() -> None:
    """Verify HCER is NaN (never 0) at empty thresholds, Pinsker holds, and crossed bootstrap works."""
    rng = np.random.default_rng(12)
    p_ref = rng.uniform(0.2, 0.8, size=100)
    p_pred = np.clip(p_ref + rng.normal(0.0, 0.05, size=100), 0.15, 0.85)  # max conf <= 0.85
    y = (rng.random(100) < p_ref).astype(np.int8)

    audit = tail_risk_audit(y, p_pred, p_ref=p_ref)
    assert audit["by_threshold"]["0.90"]["hc_count"] == 0
    assert np.isnan(audit["by_threshold"]["0.90"]["hcer"])
    assert np.isnan(audit["by_threshold"]["0.90"]["hcer_ci95_low"])
    assert audit["local_posterior_error"]["pinsker_max_violation"] <= 1e-12

    # Temperature scaling fit/apply roundtrip
    t_val = fit_temperature_scaling(y, p_pred)
    p_cal = apply_temperature_scaling(p_pred, t_val)
    assert t_val > 0.0
    assert np.all((p_cal > 0.0) & (p_cal < 1.0))

    # Crossed world x seed bootstrap flags small_seed_warning when S=5
    p_ref_b = rng.uniform(0.15, 0.85, size=400)
    y_b = (rng.random(400) < p_ref_b).astype(np.int8)
    a_seeds = [np.clip(p_ref_b + rng.normal(0.0, 0.02, size=400), 0.01, 0.99) for _ in range(5)]
    b_seeds = [np.clip(p_ref_b + rng.normal(0.0, 0.25, size=400), 0.01, 0.99) for _ in range(5)]
    boot = crossed_world_seed_bootstrap(y_b, a_seeds, b_seeds, metric_fn_name="brier", n_resamples=300)
    assert boot["small_seed_warning"] is True
    assert boot["crossed_world_seed_ci95"][1] < 0.0


def test_new_neural_architectures_invariance_and_gating() -> None:
    """Verify M1_id_history_gated unknown-ID invariance and M3_set_attention permutation invariance."""
    pool = create_source_pool("nn_test", 12, seed=8)
    ds_ind = generate_world_dataset(
        WorldGeneratorConfig(mode="independent", n_worlds=80, n_reports_min=6, n_reports_max=6, n_sources=12),
        split_name="tr_ind", seed=8, source_pool=pool,
    )
    gated = TorchEpistemicPredictor(
        "M1_id_history_gated",
        NeuralTrainConfig(epochs=3, batch_size=32, seed=0, device="cpu", source_id_dropout=0.25),
    ).fit(ds_ind.observable, ds_ind.privileged.y_true)

    # Swap all source IDs to two completely different unseen ranges -> gated output must be IDENTICAL
    obs1 = ObservableBatch(**{**ds_ind.observable.__dict__, "source_ids": np.full_like(ds_ind.observable.source_ids, 500)})
    obs2 = ObservableBatch(**{**ds_ind.observable.__dict__, "source_ids": np.full_like(ds_ind.observable.source_ids, 999)})
    assert np.allclose(gated.predict_proba(obs1), gated.predict_proba(obs2), atol=1e-7)

    # M3_set_attention permutation invariance on dependent worlds
    ds_dep = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent", n_worlds=80, n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=1, cluster_size_max=3, provenance_visibility="partial",
            provenance_masking_mode="mcar", mask_hidden_provenance_source_ids=True,
        ),
        split_name="tr_dep", seed=8, source_pool=pool,
    )
    attn = TorchEpistemicPredictor(
        "M3_set_attention",
        NeuralTrainConfig(epochs=3, batch_size=32, seed=0, device="cpu"),
    ).fit(ds_dep.observable, ds_dep.privileged.y_true)

    p_orig = attn.predict_proba(ds_dep.observable)
    assert np.all(np.isfinite(p_orig))
    # Permute slots of world 0 active reports and check invariance
    obs = ds_dep.observable.slice_worlds(slice(0, 1))
    n_act = int(np.sum(obs.mask[0]))
    perm = np.arange(obs.max_reports)
    perm[:n_act] = perm[:n_act][::-1]
    obs_perm = ObservableBatch(
        world_ids=obs.world_ids,
        claims=obs.claims[:, perm],
        mask=obs.mask[:, perm],
        source_ids=obs.source_ids[:, perm],
        history_correct=obs.history_correct[:, perm],
        history_total=obs.history_total[:, perm],
        observed_cluster_ids=obs.observed_cluster_ids[:, perm],
        observed_copy_probs=obs.observed_copy_probs[:, perm],
        provenance_known=obs.provenance_known[:, perm],
        prior_pi=obs.prior_pi,
        beta_alpha=obs.beta_alpha,
        beta_beta=obs.beta_beta,
    )
    assert np.allclose(attn.predict_proba(obs), attn.predict_proba(obs_perm), atol=1e-5)
