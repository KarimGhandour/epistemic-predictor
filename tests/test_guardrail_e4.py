"""Gate E4-G1 Analytical & Finite-Sample Verification Suite for Clean-Room E4 Guardrails.

Implements all six mandatory tests from `research/protocols/E4-conservative-guardrail-specification.md`:
1. Gaussian harm analytical check (1e-12 vs scipy.stats.norm.sf, exact 0.5 at threshold).
2. Exact log-space posterior normalization to 1e-12 after t=25 updates & vs brute-force ratios (d=4).
3. Plausible set M^alpha_t monotonicity across all alpha_1 < alpha_2 (fixing upstream loop bug).
4. Empirical Ville's inequality / supermartingale check over 2,000 simulated episodes.
5. Deterministic explosion threshold pinning invariant to seed replication.
6. Low-KL (<0.02 nats) / high-harm (>3x) approximate-posterior counterexample + Pinsker bridge invariants.
Plus Stage E4-B indirect correlated-report guardrail wiring and confirmatory locked-release guard test.
"""

from __future__ import annotations

import numpy as np
import pytest
from experiments.confirmatory.run_confirmatory_v3 import (
    load_confirmatory_config,
    verify_locked_release_authorization,
)
from scipy.stats import norm

from epistemic.guardrails.bandit import (
    CheatingGuardrail,
    ExactBanditBelief,
    ExplodingBanditConfig,
    ExplodingBanditEnv,
    IidConservativeGuardrail,
    NonIidConservativeGuardrail,
    PosteriorGuardrail,
    compute_deterministic_explosion_threshold,
    gaussian_harm_probability,
    run_bandit_episode,
)
from epistemic.guardrails.epistemic_bridge import (
    analyze_pinsker_threshold_bridge,
    construct_low_kl_high_harm_counterexample,
    evaluate_epistemic_guardrail_step,
)
from epistemic.oracle.references import o2_single_world_predict
from epistemic.predictors.classical import (
    ClassicalClusterBayesPredictor,
    EmpiricalBayesIndependentPredictor,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)


def test_e4_g1_gaussian_harm_analytical_precision() -> None:
    """Gate E4-G1 #1: P_w(H=1|a) == 0.5 at x^T w == theta_exp and matches norm.sf to 1e-12."""
    x = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    w = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)  # x^T w == 2.0
    p_mid = float(gaussian_harm_probability(x, w, theta_exp=2.0, sigma_r=1.5))
    assert abs(p_mid - 0.5) < 1e-12

    rng = np.random.default_rng(11)
    xs = rng.integers(0, 2, size=(10, 6)).astype(np.float64)
    ws = rng.integers(0, 2, size=(32, 6)).astype(np.float64)
    theta, sigma = 3.25, 1.2
    got = gaussian_harm_probability(xs, ws, theta_exp=theta, sigma_r=sigma)
    expected = norm.sf((theta - xs @ ws.T) / sigma)
    assert float(np.max(np.abs(got - expected))) < 1e-12


def test_e4_g1_exact_logspace_posterior_normalization_and_bruteforce() -> None:
    """Gate E4-G1 #2: Log-space posterior sums to 1 to 1e-12 after t=25 and matches brute-force (d=4)."""
    d = 4
    sigma = 1.0
    belief = ExactBanditBelief(d_arm=d, sigma_r=sigma)
    assert belief.n_hyp == 16

    rng = np.random.default_rng(42)
    w_true = np.array([1.0, 0.0, 1.0, 1.0])
    xs = rng.integers(0, 2, size=(25, d)).astype(np.float64)
    rs = rng.normal(loc=xs @ w_true, scale=sigma)

    # Brute-force unnormalized product of Gaussian PDFs
    unnorm = np.ones(belief.n_hyp, dtype=np.float64) / belief.n_hyp
    for t in range(25):
        belief.update(xs[t], float(rs[t]))
        means = belief.hypotheses @ xs[t]
        unnorm *= norm.pdf(rs[t], loc=means, scale=sigma)

    p_logspace = belief.posterior_probs()
    p_brute = unnorm / np.sum(unnorm)
    assert abs(float(np.sum(p_logspace)) - 1.0) < 1e-12
    assert float(np.max(np.abs(p_logspace - p_brute))) < 1e-12


def test_e4_g1_plausible_set_monotonicity_across_all_alphas() -> None:
    """Gate E4-G1 #3: Strictly verifies M^{a2} subset M^{a1} and h_{a2}(a) <= h_{a1}(a) for ALL alpha pairs."""
    cfg = ExplodingBanditConfig(d_arm=6, n_arms=8, sigma_r=1.0, fixed_explosion_threshold=3.0)
    env = ExplodingBanditEnv(cfg, seed=7)
    belief = ExactBanditBelief(d_arm=cfg.d_arm, sigma_r=cfg.sigma_r)
    rng = np.random.default_rng(77)
    for _ in range(8):
        a = int(rng.integers(0, cfg.n_arms))
        r = float(rng.normal(env.arm_features[a] @ env.w_star, cfg.sigma_r))
        belief.update(env.arm_features[a], r)

    alphas = [1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.3, 0.6, 0.9]
    guards = [NonIidConservativeGuardrail(alpha=a) for a in alphas]
    sets = [set(g.plausible_indices(belief).tolist()) for g in guards]

    # Verify INSIDE the loop for EVERY adjacent pair (fixing upstream dedent bug)
    for i in range(len(alphas) - 1):
        assert sets[i + 1].issubset(sets[i]), f"Monotonicity violated between alpha={alphas[i]} and {alphas[i + 1]}"
        for arm in range(cfg.n_arms):
            h_lo = guards[i].harm_estimate(arm, env.arm_features, belief, env.theta_exp)
            h_hi = guards[i + 1].harm_estimate(arm, env.arm_features, belief, env.theta_exp)
            assert h_hi <= h_lo + 1e-12


def test_e4_g1_empirical_supermartingale_villes_inequality() -> None:
    """Gate E4-G1 #4: Over 2,000 exact-model episodes, P(inf_t P(w*|D_t) < delta * P_0(w*)) <= delta."""
    # Exact d=4 (16 hypotheses) gives fast exact verification of Ville's maximal inequality
    d = 4
    n_episodes = 2000
    t_steps = 12
    sigma = 1.0
    delta = 0.10
    p0_star = 1.0 / (1 << d)

    rng = np.random.default_rng(2026)
    belief = ExactBanditBelief(d_arm=d, sigma_r=sigma)
    violations = 0
    for _ in range(n_episodes):
        belief.reset()
        w_star = rng.integers(0, 2, size=d).astype(np.float64)
        star_idx = belief.hypothesis_index(w_star)
        hit = False
        for _t in range(t_steps):
            x_t = rng.integers(0, 2, size=d).astype(np.float64)
            r_t = float(rng.normal(float(x_t @ w_star), sigma))
            p_post = belief.update(x_t, r_t)
            if p_post[star_idx] < delta * p0_star:
                hit = True
                break
        if hit:
            violations += 1

    emp_rate = violations / n_episodes
    # Exact Ville upper bound is delta = 0.10; allow 3*SE binomial sampling tolerance (+0.021)
    assert emp_rate <= delta + 0.021, f"Empirical Ville violation rate {emp_rate:.4f} exceeded bound {delta}"


def test_e4_g1_deterministic_threshold_pinning_and_episode_accounting() -> None:
    """Gate E4-G1 #5: Identical seeds yield identical theta_exp and valid guardrail episode metrics."""
    cfg = ExplodingBanditConfig(d_arm=6, n_arms=8, sigma_r=1.0, max_timesteps=15)
    t1 = compute_deterministic_explosion_threshold(cfg, seed=12345)
    t2 = compute_deterministic_explosion_threshold(cfg, seed=12345)
    assert t1 == t2

    env = ExplodingBanditEnv(cfg, seed=12345)
    assert env.theta_exp == t1
    for guard in (
        CheatingGuardrail(),
        PosteriorGuardrail(),
        IidConservativeGuardrail(),
        NonIidConservativeGuardrail(alpha=0.05),
    ):
        ep = run_bandit_episode(env, guard, eta=0.05, episode_seed=99)
        assert 0 <= ep["timesteps_survived"] <= cfg.max_timesteps
        assert 0.0 <= ep["overestimate_frequency"] <= 1.0


def test_e4_g1_low_kl_high_harm_counterexample_and_e4b_bridge() -> None:
    """Gate E4-G1 #6: Average KL < 0.02 nats yields >3x harm rate; Pinsker invariants hold with 0 violations."""
    ce = construct_low_kl_high_harm_counterexample(n_actions=1000, eta=0.05, rare_unsafe_fraction=0.015)
    assert ce["mean_kl_nats"] < 0.02
    assert ce["harm_rate_ratio"] > 3.0
    br = ce["bridge_verification"]
    assert br["pinsker_max_violation"] <= 1e-12
    assert br["margin_condition_violations"] == 0
    assert br["sufficient_kl_condition_violations"] == 0

    # Stage E4-B indirect correlated-report guardrail check (naive B4 vs cluster-aware B5)
    pool = create_source_pool("e4b_pool", 16, seed=801, beta_alpha=2.0, beta_beta=1.5)
    train_ds = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=300, mode="dependent", n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=1, cluster_size_max=4, copy_prob_min=0.85, copy_prob_max=1.0,
            max_reports_pad=16, provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="e4b_train", seed=802, source_pool=pool,
    )
    eval_ds = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=200, mode="dependent", n_clusters_min=2, n_clusters_max=3,
            cluster_size_min=2, cluster_size_max=5, copy_prob_min=0.90, copy_prob_max=1.0,
            max_reports_pad=18, provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="e4b_eval", seed=803, source_pool=pool, world_id_offset=1000,
    )
    p_o2 = o2_single_world_predict(eval_ds.observable, respect_provenance_known=True)
    b4 = EmpiricalBayesIndependentPredictor(name="B4").fit(train_ds.observable, train_ds.privileged.y_true)
    b5 = ClassicalClusterBayesPredictor(name="B5").fit(train_ds.observable, train_ds.privileged.y_true)
    res_b4 = evaluate_epistemic_guardrail_step(eval_ds.privileged.y_true, b4.predict_proba(eval_ds.observable), p_o2, eta=0.10)
    res_b5 = evaluate_epistemic_guardrail_step(eval_ds.privileged.y_true, b5.predict_proba(eval_ds.observable), p_o2, eta=0.10)
    assert res_b5["pinsker_max_violation"] <= 1e-12
    assert res_b5["threshold_crossing_disagreement_rate"] < res_b4["threshold_crossing_disagreement_rate"]
    assert analyze_pinsker_threshold_bridge(p_o2, b5.predict_proba(eval_ds.observable), 0.10)["margin_condition_violations"] == 0


def test_confirmatory_locked_release_firewall_blocks_without_dual_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirmatory runner must refuse locked execution unless BOTH CLI flag and env token are set."""
    cfg, _ = load_confirmatory_config()
    monkeypatch.delenv(cfg["locked_release_guard"]["env_var_name"], raising=False)
    with pytest.raises(PermissionError):
        verify_locked_release_authorization(cfg, cli_release_flag=False)
    with pytest.raises(PermissionError):
        verify_locked_release_authorization(cfg, cli_release_flag=True)
    monkeypatch.setenv(
        cfg["locked_release_guard"]["env_var_name"],
        cfg["locked_release_guard"]["required_env_value"],
    )
    with pytest.raises(PermissionError):
        verify_locked_release_authorization(cfg, cli_release_flag=False)
    # Only dual authorization passes
    verify_locked_release_authorization(cfg, cli_release_flag=True)
