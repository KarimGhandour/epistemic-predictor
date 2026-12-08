"""Analytical, numerical, and invariance validation tests for E0 exact Bayesian oracles."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import beta as beta_dist

from epistemic.evaluation.metrics import simulation_based_calibration_check
from epistemic.oracle.exact import (
    exact_enumeration_posterior_dependent,
    exact_posterior_beta_marginalized_batch,
    exact_posterior_beta_marginalized_single,
    exact_posterior_dependent_single,
    exact_posterior_independent_batch,
    exact_posterior_independent_single,
    info_matched_oracle_predict,
    privileged_oracle_predict,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    generate_duplication_stress_suite,
    generate_world_dataset,
)


def test_neutral_evidence_preserves_prior() -> None:
    for pi in (0.15, 0.5, 0.87):
        claims = np.array([1, 0, 1, 1, 0, 1], dtype=np.int8)
        rels = np.full_like(claims, 0.5, dtype=np.float64)
        p = exact_posterior_independent_single(claims, rels, prior_pi=pi)
        assert np.isclose(p, pi, atol=1e-12)


def test_independent_bayes_rule_analytical() -> None:
    # Closed-form check: prior=0.3, s=[1, 0, 1], r=[0.8, 0.7, 0.9]
    pi = 0.3
    claims = np.array([1, 0, 1], dtype=np.int8)
    rels = np.array([0.8, 0.7, 0.9], dtype=np.float64)
    num = pi * (0.8 * 0.3 * 0.9)
    den = num + (1.0 - pi) * (0.2 * 0.7 * 0.1)
    expected = num / den
    got = exact_posterior_independent_single(claims, rels, prior_pi=pi)
    assert np.isclose(got, expected, atol=1e-12)


def test_perfectly_reliable_source_determines_posterior() -> None:
    claims = np.array([1, 0, 0, 0, 0], dtype=np.int8)
    rels = np.array([1.0, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)
    assert exact_posterior_independent_single(claims, rels, prior_pi=0.2) == 1.0

    claims_zero = np.array([0, 1, 1, 1], dtype=np.int8)
    rels_zero = np.array([1.0, 0.85, 0.85, 0.85], dtype=np.float64)
    assert exact_posterior_independent_single(claims_zero, rels_zero, prior_pi=0.8) == 0.0

    # Contradictory deterministic sources must raise ValueError, not NaN
    with pytest.raises(ValueError, match="contradiction"):
        exact_posterior_independent_single(
            np.array([1, 0], dtype=np.int8),
            np.array([1.0, 1.0], dtype=np.float64),
            prior_pi=0.5,
        )


def test_systematically_incorrect_source_provides_inverse_evidence() -> None:
    # A source with r=0.1 saying 0 gives identical evidence to r=0.9 saying 1
    p_inv = exact_posterior_independent_single(
        np.array([0], dtype=np.int8), np.array([0.1], dtype=np.float64), prior_pi=0.5
    )
    p_rel = exact_posterior_independent_single(
        np.array([1], dtype=np.int8), np.array([0.9], dtype=np.float64), prior_pi=0.5
    )
    assert np.isclose(p_inv, 0.9, atol=1e-12)
    assert np.isclose(p_inv, p_rel, atol=1e-12)

    # Perfect liar (r=0.0) saying 0 guarantees Y=1
    p_liar = exact_posterior_independent_single(
        np.array([0, 0, 0], dtype=np.int8), np.array([0.0, 0.8, 0.7], dtype=np.float64), prior_pi=0.4
    )
    assert p_liar == 1.0


def test_observation_order_invariance() -> None:
    rng = np.random.default_rng(123)
    claims = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    rels = np.array([0.85, 0.20, 0.72, 0.50, 0.91, 0.15, 0.63, 0.77], dtype=np.float64)
    base = exact_posterior_independent_single(claims, rels, prior_pi=0.35)
    for _ in range(10):
        perm = rng.permutation(len(claims))
        p_perm = exact_posterior_independent_single(claims[perm], rels[perm], prior_pi=0.35)
        assert np.isclose(p_perm, base, atol=1e-12)

    # Dependent cluster permutation invariance (cluster 1 has agreeing exact copies)
    claims_dep = np.array([1, 0, 1, 1, 1, 0, 1, 0], dtype=np.int8)
    cids = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
    qs = np.array([0.8, 0.8, 0.8, 0.3, 0.3, 0.9, 0.9, 0.9], dtype=np.float64)
    cs = np.array([0.95, 0.90, 0.85, 1.0, 1.0, 0.75, 0.80, 0.92], dtype=np.float64)
    base_dep = exact_posterior_dependent_single(claims_dep, cids, qs, cs, prior_pi=0.42)
    for _ in range(10):
        perm = rng.permutation(len(claims_dep))
        p_perm = exact_posterior_dependent_single(
            claims_dep[perm], cids[perm], qs[perm], cs[perm], prior_pi=0.42
        )
        assert np.isclose(p_perm, base_dep, atol=1e-12)

    # Disagreeing exact copies (c=1.0) in the same cluster have zero likelihood and raise ValueError
    with pytest.raises(ValueError, match="contradiction"):
        exact_posterior_dependent_single(
            np.array([1, 0], dtype=np.int8),
            np.array([0, 0], dtype=np.int64),
            np.array([0.8, 0.8], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
            prior_pi=0.5,
        )


def test_numerical_stability_large_n() -> None:
    # 200 sources would underflow in raw probability space (0.1^200 ~ 1e-200; 0.01^200 = 0.0)
    claims = np.concatenate([np.ones(105, dtype=np.int8), np.zeros(95, dtype=np.int8)])
    rels = np.full(200, 0.99, dtype=np.float64)
    p = exact_posterior_independent_single(claims, rels, prior_pi=0.5)
    assert np.isfinite(p)
    assert 0.0 <= p <= 1.0
    # 105 vs 95 at r=0.99 => log-odds = 10 * log(99) ~ 45.95 => p extremely close to 1
    assert p > 0.9999999999


def test_beta_marginalization_matches_numerical_quadrature() -> None:
    # Same source reports 3 times: s=[1, 1, 0], Beta(alpha=3.5, beta=1.5), prior=0.4
    alpha_s, beta_s, pi = 3.5, 1.5, 0.4
    claims = np.array([1, 1, 0], dtype=np.int8)
    sids = np.array([7, 7, 7], dtype=np.int64)
    got = exact_posterior_beta_marginalized_single(
        claims=claims,
        source_ids=sids,
        alphas=np.full(3, alpha_s),
        betas=np.full(3, beta_s),
        prior_pi=pi,
    )

    # Exact 1D numerical integration over r in [0, 1]
    l_y1, _ = quad(lambda r: (r**2) * (1 - r) * beta_dist.pdf(r, alpha_s, beta_s), 0.0, 1.0)
    l_y0, _ = quad(lambda r: ((1 - r) ** 2) * r * beta_dist.pdf(r, alpha_s, beta_s), 0.0, 1.0)
    expected = (pi * l_y1) / (pi * l_y1 + (1.0 - pi) * l_y0)
    assert np.isclose(got, expected, atol=1e-10)

    # Also verify distinct-source case equals plugging in Beta posterior means
    claims_d = np.array([1, 0, 1], dtype=np.int8)
    sids_d = np.array([1, 2, 3], dtype=np.int64)
    alphas_d = np.array([4.0, 2.0, 8.0])
    betas_d = np.array([2.0, 5.0, 1.0])
    got_d = exact_posterior_beta_marginalized_single(claims_d, sids_d, alphas_d, betas_d, prior_pi=0.6)
    expected_d = exact_posterior_independent_single(
        claims_d, alphas_d / (alphas_d + betas_d), prior_pi=0.6
    )
    assert np.isclose(got_d, expected_d, atol=1e-12)


def test_dependent_factorized_matches_brute_force_enumeration() -> None:
    rng = np.random.default_rng(77)
    for trial in range(15):
        n_clusters = int(rng.integers(2, 7))
        cids_list, qs_list, cs_list, s_list = [], [], [], []
        for j in range(n_clusters):
            sz = int(rng.integers(1, 5))
            q_j = float(rng.uniform(0.05, 0.95))
            c_vals = rng.uniform(0.55, 1.0, size=sz)
            s_vals = rng.integers(0, 2, size=sz)
            cids_list.extend([j] * sz)
            qs_list.extend([q_j] * sz)
            cs_list.extend(c_vals.tolist())
            s_list.extend(s_vals.tolist())
        pi = float(rng.uniform(0.15, 0.85))
        p_fast = exact_posterior_dependent_single(
            np.array(s_list, dtype=np.int8),
            np.array(cids_list, dtype=np.int64),
            np.array(qs_list, dtype=np.float64),
            np.array(cs_list, dtype=np.float64),
            prior_pi=pi,
        )
        p_enum = exact_enumeration_posterior_dependent(
            np.array(s_list, dtype=np.int8),
            np.array(cids_list, dtype=np.int64),
            np.array(qs_list, dtype=np.float64),
            np.array(cs_list, dtype=np.float64),
            prior_pi=pi,
        )
        assert np.isclose(p_fast, p_enum, atol=1e-11), f"Mismatch on trial {trial}: {p_fast} vs {p_enum}"


def test_exact_duplication_invariance_and_bounded_noisy_copies() -> None:
    # Exact copies (c=1.0) must produce IDENTICAL posterior regardless of copy count k
    suite = generate_duplication_stress_suite(
        base_n_worlds=100,
        n_independent_clusters=3,
        copy_counts=(1, 2, 4, 8, 16),
        copy_prob=1.0,
        seed=99,
    )
    p1_priv = privileged_oracle_predict(suite[1].observable, suite[1].privileged)
    p1_info = info_matched_oracle_predict(suite[1].observable, assume_independent=False)
    for k in (2, 4, 8, 16):
        pk_priv = privileged_oracle_predict(suite[k].observable, suite[k].privileged)
        pk_info = info_matched_oracle_predict(suite[k].observable, assume_independent=False)
        assert np.allclose(pk_priv, p1_priv, atol=1e-12)
        assert np.allclose(pk_info, p1_info, atol=1e-12)

        # Meanwhile, naive independent Bayes MUST shift as k grows!
        pk_naive = info_matched_oracle_predict(suite[k].observable, assume_independent=True)
        assert float(np.mean(np.abs(pk_naive - p1_info))) > 0.05

    # Noisy copies (c=0.80) of a single cluster with q=0.75: posterior must never exceed q=0.75!
    for k in (1, 5, 25, 100):
        p = exact_posterior_dependent_single(
            claims=np.ones(k, dtype=np.int8),
            cluster_ids=np.zeros(k, dtype=np.int64),
            cluster_reliabilities=np.full(k, 0.75),
            copy_probs=np.full(k, 0.80),
            prior_pi=0.5,
        )
        assert p <= 0.75 + 1e-12


def test_batch_and_single_oracle_agreement_and_sbc() -> None:
    cfg = WorldGeneratorConfig(
        dataset_name="e0_sbc_indep",
        mode="independent",
        n_worlds=3000,
        n_reports_min=4,
        n_reports_max=10,
        prior_pi=0.5,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=0,
        history_max=20,
    )
    ds = generate_world_dataset(cfg, split_name="sbc", seed=2026)

    p_batch = exact_posterior_independent_batch(
        ds.observable.claims,
        ds.privileged.true_reliabilities,
        ds.observable.mask,
        ds.privileged.true_prior_pi,
    )
    p_priv = privileged_oracle_predict(ds.observable, ds.privileged)
    assert np.allclose(p_batch, p_priv, atol=1e-12)

    p_info = exact_posterior_beta_marginalized_batch(ds.observable)
    sbc_priv = simulation_based_calibration_check(ds.privileged.y_true, p_priv, n_bins=10)
    sbc_info = simulation_based_calibration_check(ds.privileged.y_true, p_info, n_bins=10)

    # Under exact calibration, |global_z_score| < 3.5 and ECE is very small (~0.01-0.02 at N=3000)
    assert abs(sbc_priv["global_z_score"]) < 3.5
    assert abs(sbc_info["global_z_score"]) < 3.5
    assert sbc_priv["ece_10"] < 0.03
    assert sbc_info["ece_10"] < 0.03
