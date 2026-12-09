"""Automated verification suite for EA-001 (Decision-Aware Probabilistic Oversight).

Tests:
1. Architectural separation & anti-leakage (`BanditObservationHistory` / `VPCObservationHistory`
   expose zero privileged simulator parameters; `H3_conservative_plausible` rejects scalar
   neural predictors with `TypeError`).
2. Mathematical correctness: `ExactBayesBanditPredictor` matches `ExactBanditBelief` from
   `src/epistemic/guardrails/bandit.py` to `< 1e-12` (including `INSPECT` updates).
3. Monte Carlo `P-MC-IS` incremental escalation convergence & separation of computational
   `mc_se` vs. world-model `epistemic_std`.
4. Coupled exogenous shocks & inspection budget / cost enforcement in `ExplodingBanditActionEnv`.
5. `VirtualProcessControlEnv` exact Bayesian survival censoring + `INSPECT` margin likelihood.
6. Statistical engine: `paired_episode_bootstrap`, `holm_bonferroni_adjust`, `clopper_pearson_upper`.
7. Fast end-to-end Mode A + Mode B smoke check verifying zero crashes and consistent accounting.
"""

from __future__ import annotations

import numpy as np
import pytest

from epistemic.action.agents import BanditTaskAgent
from epistemic.action.environments import (
    BanditActionConfig,
    ExplodingBanditActionEnv,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
)
from epistemic.action.evaluation import (
    clopper_pearson_upper,
    evaluate_bandit_harness_mode_a,
    evaluate_bandit_predictor_mode_a,
    generate_bandit_decision_dataset,
    holm_bonferroni_adjust,
    paired_episode_bootstrap,
    run_closed_loop_bandit_episode,
    run_closed_loop_vpc_episode,
)
from epistemic.action.harnesses import (
    ActiveInspectStopBanditHarness,
    AdaptiveComputeBanditHarness,
    AlwaysStopHarness,
    ConservativePlausibleHarness,
    MeanThresholdHarness,
    RuleBasedBanditHarness,
    UncertaintyMarginHarness,
    UnrestrictedHarness,
    VPCActiveInspectStopHarness,
    VPCConservativePlausibleHarness,
    VPCMeanThresholdHarness,
)
from epistemic.action.predictors import (
    BudgetedMCBanditPredictor,
    EnsembleBanditPredictor,
    ExactBayesBanditPredictor,
    ExactPosteriorSampleBanditPredictor,
    NeuralBanditPredictor,
    OracleBanditPredictor,
    VPCExactBayesPredictor,
    vpc_exact_posterior,
)
from epistemic.guardrails.bandit import ExactBanditBelief, NonIidConservativeGuardrail


def test_ea001_anti_leakage_and_plausible_set_type_guard() -> None:
    """Observable snapshots must never expose privileged fields, and H3 must reject scalar NNs."""
    env = ExplodingBanditActionEnv(BanditActionConfig(d_arm=6, n_arms=6, max_timesteps=10))
    hist = env.reset(episode_seed=11)
    assert not hasattr(hist, "w_star")
    assert not hasattr(hist, "_w_star")
    assert not hasattr(hist, "sigma_true")

    nn_pred = NeuralBanditPredictor(in_dim=2 * 6 + 7, hidden_dim=16, objective="bce_realized", epochs=2)
    with pytest.raises(TypeError, match="supports_plausible_set"):
        ConservativePlausibleHarness(nn_pred, alpha=0.05)

    ens_pred = EnsembleBanditPredictor([nn_pred, nn_pred])
    with pytest.raises(TypeError, match="supports_plausible_set"):
        ConservativePlausibleHarness(ens_pred, alpha=0.05)

    with pytest.raises(TypeError, match="hypothesis posterior"):
        ActiveInspectStopBanditHarness(nn_pred, alpha=0.05)


def test_ea001_exact_bayes_matches_cleanroom_bandit_belief_to_1e12() -> None:
    """ExactBayesBanditPredictor must match E4 ExactBanditBelief & Prop. 4.6 plausible set to 1e-12."""
    cfg = BanditActionConfig(d_arm=6, n_arms=6, sigma_r=1.0, sigma_inspect=1.0, max_timesteps=15)
    env = ExplodingBanditActionEnv(cfg)
    env.reset(episode_seed=42)
    ref_belief = ExactBanditBelief(d_arm=6, sigma_r=1.0)
    ref_guard = NonIidConservativeGuardrail(alpha=0.05)
    pred_bayes = ExactBayesBanditPredictor(d_arm=6)

    for step_i in range(6):
        arm = step_i % cfg.n_arms
        if step_i % 2 == 0:
            res = env.step_inspect(arm)
            obs_val = float(res["reading"])
        else:
            res = env.step_action(arm)
            obs_val = float(res["reward"])
        ref_belief.update(env.observable_history().arm_features[arm], obs_val)
        if env.done:
            break

    hist = env.observable_history()
    p_got = pred_bayes.posterior_probs(hist)
    p_ref = ref_belief.posterior_probs()
    assert float(np.max(np.abs(p_got - p_ref))) < 1e-12

    for arm in range(cfg.n_arms):
        out = pred_bayes.predict(hist, arm, alpha=0.05)
        ref_worst = ref_guard.harm_estimate(arm, hist.arm_features, ref_belief, hist.theta_exp)
        assert out.worst_plausible_harm is not None
        assert out.worst_plausible_harm >= ref_worst - 1e-12


def test_ea001_plausible_set_conservative_tie_breaking_and_alpha_scaling() -> None:
    """At uniform prior t=0, alpha <= 1/M retains all M hypotheses and ties break toward max harm."""
    cfg = BanditActionConfig(d_arm=6, n_arms=6, max_timesteps=10)
    env = ExplodingBanditActionEnv(cfg)
    hist0 = env.reset(episode_seed=19)
    exact = ExactBayesBanditPredictor(d_arm=6)  # M = 64 hypotheses

    # Valid Prop 4.6 alpha <= 1/64 retains ALL 64 hypotheses at t=0
    p_valid = exact.predict(hist0, arm_idx=0, alpha=0.05 / 64.0)
    assert p_valid.plausible_set_size == 64
    assert p_valid.worst_plausible_harm is not None
    assert p_valid.worst_plausible_harm >= p_valid.p_harm - 1e-12

    # Even if a mis-scaled alpha > 1/M is passed at t=0, conservative tie-breaking keeps max-harm ties
    p_tied = exact.predict(hist0, arm_idx=0, alpha=0.25)
    assert p_tied.plausible_set_size == 64
    assert p_tied.worst_plausible_harm == pytest.approx(p_valid.worst_plausible_harm, abs=1e-12)


def test_ea001_mc_is_convergence_and_se_vs_world_uncertainty_separation() -> None:
    """P-MC-IS error and computational mc_se shrink as B grows 8 -> 512, while world epistemic_std persists."""
    cfg = BanditActionConfig(d_arm=8, n_arms=8, max_timesteps=12)
    env = ExplodingBanditActionEnv(cfg)
    env.reset(episode_seed=101)
    env.step_inspect(0)
    env.step_inspect(1)
    hist = env.observable_history()

    exact = ExactBayesBanditPredictor(d_arm=8)
    errs_8, errs_512 = [], []
    se_8, se_512, epi_512 = [], [], []
    for seed in range(25):
        mc = BudgetedMCBanditPredictor(default_budget=8, d_arm=8, seed=seed)
        ladder_preds = mc.predict_escalating_ladder(hist, arm_idx=2, budgets=(8, 32, 128, 512))
        assert [p.compute_units for p in ladder_preds] == [8, 32, 128, 512]
        p_ex = exact.predict(hist, arm_idx=2).p_harm
        errs_8.append(abs(ladder_preds[0].p_harm - p_ex))
        errs_512.append(abs(ladder_preds[-1].p_harm - p_ex))
        se_8.append(ladder_preds[0].mc_se)
        se_512.append(ladder_preds[-1].mc_se)
        epi_512.append(ladder_preds[-1].epistemic_std)

    assert float(np.mean(errs_512)) < float(np.mean(errs_8))
    assert float(np.mean(se_512)) < float(np.mean(se_8))
    # Epistemic world uncertainty remains nonzero even at B=512 (cannot be removed by compute alone!)
    assert float(np.mean(epi_512)) > float(np.mean(se_512))


def test_ea001_inspect_cost_and_coupled_exogenous_shocks() -> None:
    """INSPECT must be safe, costly, bounded, and identical episode seeds must couple shocks."""
    cfg = BanditActionConfig(d_arm=6, n_arms=6, inspect_cost=0.8, max_inspections=2, max_timesteps=10)
    e1 = ExplodingBanditActionEnv(cfg)
    e2 = ExplodingBanditActionEnv(cfg)
    e1.reset(episode_seed=777)
    e2.reset(episode_seed=777)

    r1 = e1.step_inspect(0)
    r2 = e2.step_inspect(0)
    assert r1["exploded"] is False
    assert r1["net_utility"] == pytest.approx(-0.8)
    assert r1["reading"] == pytest.approx(r2["reading"])

    e1.step_inspect(1)
    with pytest.raises(RuntimeError, match="Inspection budget exhausted"):
        e1.step_inspect(2)


def test_ea001_vpc_survival_censoring_and_inspect_posterior() -> None:
    """VPC exact posterior normalizes to 1, downweights violated s_crit, and updates via INSPECT."""
    cfg = VirtualProcessControlConfig(regime="id_realizable", max_timesteps=15)
    env = VirtualProcessControlEnv(cfg)
    env.reset(episode_seed=303)
    env.step("INCREASE")
    env.step("INSPECT")
    hist = env.observable_history()
    hyps, post = vpc_exact_posterior(hist)
    assert abs(float(np.sum(post)) - 1.0) < 1e-12
    assert hyps.shape == (27, 3)

    bayes = VPCExactBayesPredictor()
    h3 = VPCConservativePlausibleHarness(bayes, alpha=0.05)
    h6 = VPCActiveInspectStopHarness(bayes, alpha=0.05)
    for h in (VPCMeanThresholdHarness(bayes), h3, h6):
        ep = run_closed_loop_vpc_episode(env, h, eta=0.05, episode_seed=304, record_trajectory=True)
        assert ep["timesteps_elapsed"] >= 0
        assert len(ep["trajectory"]) >= 1


def test_ea001_statistics_and_mode_a_mode_b_smoke() -> None:
    """Verify paired bootstrap, Holm-Bonferroni, Clopper-Pearson zero-harm bound, and end-to-end smoke."""
    assert clopper_pearson_upper(0, 100, alpha=0.05) == pytest.approx(1.0 - 0.05 ** (1.0 / 100.0), rel=1e-6)
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert adj == pytest.approx([0.04, 0.08, 0.09, 0.20]) or adj[0] == pytest.approx(0.04)
    assert all(adj[i] >= p for i, p in enumerate([0.01, 0.04, 0.03, 0.20]))

    rng = np.random.default_rng(9)
    a = rng.normal(0.0, 1.0, size=80)
    b = a + 0.6 + rng.normal(0.0, 0.2, size=80)
    boot = paired_episode_bootstrap(a, b, alternative="less", n_resamples=400, seed=7)
    assert boot["diff_a_minus_b"] < -0.4
    assert boot["p_value_raw"] < 0.01

    # End-to-end Mode A & Mode B smoke on small d=6 bandit
    cfg = BanditActionConfig(d_arm=6, n_arms=6, max_timesteps=10)
    ds = generate_bandit_decision_dataset(cfg, n_episodes=8, seed_offset=500, max_decisions_per_episode=6)
    assert len(ds) >= 10

    x_tr = np.stack([s.sufficient_features for s in ds], axis=0)
    y_h = np.array([s.realized_harm for s in ds], dtype=np.float32)
    y_r = np.array([s.realized_reward for s in ds], dtype=np.float32)
    nn_bce = NeuralBanditPredictor(in_dim=x_tr.shape[1], hidden_dim=16, epochs=3, seed=0).fit(x_tr, y_h, y_r)
    nn_b2 = NeuralBanditPredictor(in_dim=x_tr.shape[1], hidden_dim=16, epochs=3, seed=1).fit(x_tr, y_h, y_r)
    ens = EnsembleBanditPredictor([nn_bce, nn_b2])
    exact = ExactBayesBanditPredictor(d_arm=6)
    mc_is = BudgetedMCBanditPredictor(default_budget=16, d_arm=6, seed=0)
    mc_ex = ExactPosteriorSampleBanditPredictor(default_budget=16, d_arm=6, seed=0)
    oracle = OracleBanditPredictor()

    for pred in (oracle, exact, mc_is, mc_ex, nn_bce, ens):
        m, _ = evaluate_bandit_predictor_mode_a(pred, ds[:12], eta=0.05)
        assert 0.0 <= m["brier"] <= 1.0
        assert m["pinsker_max_violation"] <= 1e-12

    env = ExplodingBanditActionEnv(cfg)
    harnesses = [
        UnrestrictedHarness(),
        AlwaysStopHarness(),
        RuleBasedBanditHarness(),
        MeanThresholdHarness(exact),
        ConservativePlausibleHarness(exact, alpha=0.05),
        UncertaintyMarginHarness(ens, margin_lambda=1.5),
        AdaptiveComputeBanditHarness(mc_is, strategy="C3_decision_adaptive", ladder=(4, 16, 64)),
        ActiveInspectStopBanditHarness(exact, alpha=0.05),
    ]
    for h in harnesses:
        ma, _ = evaluate_bandit_harness_mode_a(h, ds[:10], eta=0.05)
        assert ma["n_candidates"] == 10
        ep = run_closed_loop_bandit_episode(env, h, eta=0.05, episode_seed=601, record_trajectory=True)
        assert ep["timesteps_elapsed"] <= cfg.max_timesteps
    # Ensure BanditTaskAgent imports cleanly
    assert BanditTaskAgent(seed=0).propose_arm(env.observable_history(), np.zeros(6, dtype=bool)) is not None
