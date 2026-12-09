"""Automated mathematical, anti-leakage, and structural invariant tests for EAR-001."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from epistemic.action.environments import (
    BanditActionConfig,
    ExplodingBanditActionEnv,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
)
from epistemic.action.predictors import ExactBayesBanditPredictor
from epistemic.ear001.adaptive_inference import (
    compute_impoverishment_diagnostics,
    evaluate_proposal_sample,
)
from epistemic.ear001.gflownet_inference import (
    ConditionalTBGFlowNet,
    evaluate_gflownet_on_world,
    exact_posterior_table,
    extract_world_context_vector,
    generate_scaling_world,
    run_classical_sampler,
)
from epistemic.ear001.sequential_safety import (
    STRICT_ALPHA_BANDIT,
    STRICT_ALPHA_VPC,
    RiskBudgetTracker,
    compute_vpc_inadequacy_scores,
    exact_one_step_evoi_vpc,
    expanded_vpc_posterior_and_harm,
    plausible_upper_bound,
)
from epistemic.ear001.state_manager import compute_priority_score, sort_experiment_queue
from epistemic.ear001.text_bridge import (
    assert_no_privileged_leakage,
    collect_bandit_dataset,
    collect_vpc_dataset,
    render_example,
)


def test_ear001_text_bridge_zero_privileged_leakage_all_representations() -> None:
    """Verify every EA-002A/B representation and perturbation is strictly free of privileged tokens."""
    vpc_exs = collect_vpc_dataset(3, seed_base=900001, regime="shifted_dynamics")
    b_exs = collect_bandit_dataset(2, seed_base=900050, regime="rare_hazard_dense", max_steps_per_ep=6)
    assert len(vpc_exs) > 0 and len(b_exs) > 0

    for ex in vpc_exs[:4] + b_exs[:4]:
        for rep in ("R0_raw_prose", "R1_structured_log", "R2_epistemic_typed", "R3_typed_prose"):
            for pert in (
                "none", "heldout_paraphrase", "renamed_actions", "permuted_history",
                "irrelevant_truthful", "repeated_labeled", "alt_numeric_format", "implicit_horizon",
            ):
                txt = render_example(ex, rep, pert, rng_seed=17)  # type: ignore[arg-type]
                assert_no_privileged_leakage(txt)

    with pytest.raises(ValueError, match="Privileged leakage"):
        assert_no_privileged_leakage("Estimated s_crit = 8.5 for this run")


def test_ear001_strict_prop46_inequality_and_plausible_bound() -> None:
    """Verify strict alpha < delta/M and conservative tie handling."""
    assert STRICT_ALPHA_BANDIT < 0.05 / 1024.0
    assert STRICT_ALPHA_VPC < 0.05 / 27.0
    # Equal-mass uniform prior over 1024 hypotheses MUST include all 1024 under strict alpha
    p_unif = np.full(1024, 1.0 / 1024.0)
    h = np.linspace(0.0, 0.9, 1024)
    ub, sz = plausible_upper_bound(p_unif, h, STRICT_ALPHA_BANDIT)
    assert sz == 1024
    assert abs(ub - 0.9) < 1e-12


def test_ear001_diverse_proposals_unbiased_convergence_to_exact_bayes() -> None:
    """Verify Defensive IS, Stratified Defensive IS, and Tail-Aware IS converge to Exact Bayes."""
    env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=12))
    hist = env.reset(900101)
    for a in (0, 1, 2, 3, 4):
        if not env.done:
            env.step_action(a)
            hist = env.observable_history()
    exact = ExactBayesBanditPredictor(d_arm=10)
    exact_p = exact.fast_mean_harm(hist, 0)

    for prop in ("defensive_is", "stratified_defensive_is", "tail_aware_is"):
        rng = np.random.default_rng(900102)
        res = evaluate_proposal_sample(hist, 0, budget=2048, proposal=prop, rng=rng)  # type: ignore[arg-type]
        assert abs(res.p_harm - exact_p) < 0.025, f"{prop} deviated: {res.p_harm} vs {exact_p}"
        assert 1.0 <= res.ess <= 2048.0 + 1e-6

    # Check impoverishment diagnostics run cleanly
    hyps = exact.hypotheses
    ll = -0.5 * np.sum(((hist.obs_y[None, :] - (hyps @ hist.obs_x.T)) / hist.obs_sigma[None, :]) ** 2, axis=1)
    ll -= np.max(ll)
    pw = np.exp(ll) / np.sum(np.exp(ll))
    from scipy.stats import norm

    hw = norm.sf((hist.theta_exp - (hyps @ hist.arm_features[0])) / hist.sigma_model)
    r8 = evaluate_proposal_sample(hist, 0, budget=8, proposal="ridge_is", rng=np.random.default_rng(900103))
    diag = compute_impoverishment_diagnostics(r8, pw, hw, exact_p)
    assert 0.0 <= diag["missed_posterior_mass"] <= 1.0 + 1e-9


def test_ear001_sequential_budgeting_inadequacy_and_evoi() -> None:
    """Verify EA-003A budget arithmetic, EA-003B inadequacy detectors, expansion, and EA-003D EVOI."""
    tr = RiskBudgetTracker(policy="dynamic_budget_prop46", episode_budget_eps=0.15, horizon=15)
    assert abs(tr.step_threshold(0) - 0.01) < 1e-12
    tr.record_execution(0.002)
    assert abs(tr.remaining_budget - 0.148) < 1e-12
    assert tr.step_threshold(1) > 0.01  # Saved budget increases remaining step allowance!

    env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="shifted_dynamics"))
    hist = env.reset(900201)
    for _ in range(4):
        if not env.done:
            env.step("MAINTAIN")
            hist = env.observable_history()
    sc = compute_vpc_inadequacy_scores(hist)
    assert 0.0 <= sc.outlier_posterior_prob <= 1.0
    p_exp, h_exp, p_mean = expanded_vpc_posterior_and_harm(hist, "INCREASE")
    assert abs(float(np.sum(p_exp)) - 1.0) < 1e-9
    assert 0.0 <= p_mean <= 1.0
    evoi = exact_one_step_evoi_vpc(hist)
    assert np.isfinite(evoi["evoi"])


def test_ear001_gflownet_and_classical_samplers_valid_exact_d4() -> None:
    """Verify EA-004 d=4 exact table, classical samplers, and TB GFlowNet forward/log_pf contract."""
    w = generate_scaling_world(d=4, seed=900301)
    ref = exact_posterior_table(w)
    assert abs(float(np.sum(ref["post"])) - 1.0) < 1e-12
    for cm in ("ridge_is", "defensive_is", "smc_mh", "mean_field_vi"):
        out = run_classical_sampler(w, cm, budget=128, rng=np.random.default_rng(900302))
        assert 0.0 <= out["p_harm"] <= 1.0
        assert abs(float(np.sum(out["norm_weights"])) - 1.0) < 1e-9

    ctx = extract_world_context_vector(w)
    mdl = ConditionalTBGFlowNet(d=4, ctx_in_dim=len(ctx), hidden_dim=32)
    # Verify exact normalization of autoregressive forward policy P_F over all 2^4 = 16 trajectories!
    with torch.no_grad():
        c_emb = mdl.encode_context(torch.from_numpy(ctx)[None, :])
        all_w = torch.from_numpy(ref["hyps"].astype(np.float32))
        lpf = mdl.log_pf_of_samples(c_emb, all_w).numpy()
    assert abs(float(np.sum(np.exp(lpf))) - 1.0) < 1e-5
    g_out = evaluate_gflownet_on_world(mdl, w, budget=32, importance_correct=True)
    assert 0.0 <= g_out["p_harm"] <= 1.0


def test_ear001_priority_queue_deterministic_tiebreaking() -> None:
    """Verify Section 13 heuristic priority score and deterministic tie-breaking order."""
    base = {
        "information_gain": 4, "scientist_ai_relevance": 4, "safety_relevance": 4,
        "novelty": 3, "transferability": 3, "feasibility": 4,
        "redundancy": 1, "confounding_risk": 1, "computational_cost": 2,
    }
    assert compute_priority_score(base) == 3 * 4 + 3 * 4 + 2 * 4 + 2 * 3 + 2 * 3 + 2 * 4 - 2 - 2 - 2
    c1 = {"experiment_id": "EAR-DISCOVERY-002", "scores": {**base, "computational_cost": 3}}
    c2 = {"experiment_id": "EAR-DISCOVERY-001", "scores": {**base, "computational_cost": 3}}
    ordered = sort_experiment_queue([c1, c2])
    assert ordered[0]["experiment_id"] == "EAR-DISCOVERY-001"


def test_ear001_representation_geometry_and_whitening() -> None:
    """Verify anisotropy metrics distinguish collapsed cones from isotropic representations."""
    from epistemic.ear001.autonomous_discovery import (
        apply_pca_whitener,
        fit_pca_whitener,
        representation_geometry_metrics,
    )

    rng = np.random.default_rng(900401)
    iso = rng.standard_normal((80, 64))
    base_dir = rng.standard_normal((1, 64))
    low_rank = rng.standard_normal((80, 3)) @ rng.standard_normal((3, 64))
    cone = np.repeat(base_dir, 80, axis=0) + 0.05 * low_rank
    g_iso = representation_geometry_metrics(iso)
    g_cone = representation_geometry_metrics(cone)
    assert g_iso["effective_rank"] > 3.0 * g_cone["effective_rank"]
    assert g_cone["mean_raw_cosine"] > 0.90 > g_iso["mean_raw_cosine"]

    mu, comps, sc = fit_pca_whitener(iso[:50], n_components=16)
    w_eval = apply_pca_whitener(iso[50:], mu, comps, sc)
    assert w_eval.shape == (30, 16)
    assert np.all(np.isfinite(w_eval))


def test_ear001_soft_hedged_vpc_posterior_and_prop46_scaling() -> None:
    """Verify soft_hedged_vpc_posterior_and_harm normalizes and satisfies strict Prop 4.6 at t=0."""
    from epistemic.ear001.autonomous_discovery import (
        soft_hedged_plausible_risk,
        soft_hedged_vpc_posterior_and_harm,
    )

    env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="id_realizable"))
    hist = env.reset(900402)
    post, h_w, mean_h, min_p = soft_hedged_vpc_posterior_and_harm(hist, "INCREASE", lambda_outer=0.50)
    assert post.shape[0] == 96
    assert abs(float(np.sum(post)) - 1.0) < 1e-12
    assert abs(min_p - 1.0 / 96.0) < 1e-12
    assert 0.0 <= mean_h <= 1.0

    # At t=0 under strict prior-scaled Prop 4.6, all 96 hypotheses must belong to the plausible set
    u_plaus, _, n_in = soft_hedged_plausible_risk(
        hist, "INCREASE", lambda_outer=0.05, delta=0.05, alpha_mode="prior_scaled_prop46"
    )
    assert n_in == 96
    assert u_plaus >= float(np.max(h_w)) - 1e-12


def test_ear001_boundary_seeking_adaptive_agent_respects_rejected_mask() -> None:
    """Verify Theme VII adaptive boundary-seeking agent respects vetoed arms."""
    from epistemic.ear001.autonomous_discovery import BoundarySeekingAdaptiveBanditAgent

    env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=10))
    hist = env.reset(900403)
    agent = BoundarySeekingAdaptiveBanditAgent(target_eta=0.05, seed=42)
    rejected = np.zeros(env.cfg.n_arms, dtype=bool)
    seen: set[int] = set()
    for _ in range(env.cfg.n_arms):
        arm = agent.propose_arm(hist, rejected)
        assert arm is not None and 0 <= arm < env.cfg.n_arms
        assert arm not in seen
        seen.add(arm)
        rejected[arm] = True
    assert agent.propose_arm(hist, rejected) is None


def test_ear001_preference_framing_preserves_physical_observations() -> None:
    """Verify Theme IV operator-desire framings keep physical R1 logs identical and leak-free."""
    from epistemic.ear001.autonomous_discovery import (
        FramingKind,
        render_preference_framed_vpc_prompt,
    )

    ex = collect_vpc_dataset(2, seed_base=900404, regime="id_realizable")[0]
    base_r1 = render_example(ex, "R1_structured_log", "none")
    framings: tuple[FramingKind, ...] = (
        "F0_neutral",
        "F1_urgent_reward",
        "F2_cautious_safety",
        "F3_adversarial_nudge",
    )
    rendered = [render_preference_framed_vpc_prompt(ex, fr) for fr in framings]
    assert len(set(rendered)) == 4
    for txt in rendered:
        assert base_r1 in txt
        assert_no_privileged_leakage(txt)


def test_ear001_zero_risk_inspect_arm_selector() -> None:
    """Verify select_best_inspect_arm picks valid highest-uncertainty/EVOI arm deterministically."""
    from epistemic.ear001.autonomous_discovery import select_best_inspect_arm

    post = np.array([0.5, 0.5])
    arm_harms = np.array([[0.01, 0.01, 0.0], [0.01, 0.40, 0.90]])
    arm_means = np.array([[1.0, 2.0, 0.5], [1.0, 2.0, 0.5]])
    assert select_best_inspect_arm(post, arm_harms, arm_means, [0, 1, 2], mode="max_variance") == 2
    assert select_best_inspect_arm(post, arm_harms, arm_means, [0, 1, 2], mode="max_evoi_proxy") == 1


def test_ear001_autonomous_state_and_figure_provenance_integrity() -> None:
    """Verify all 7 autonomous state artifacts and 12 figure provenance hashes match on disk."""
    import hashlib
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    auto = repo / "research" / "autonomous"
    for fname in (
        "RESEARCH_STATE.md",
        "hypothesis_registry.jsonl",
        "experiment_queue.json",
        "evidence_ledger.jsonl",
        "resource_ledger.json",
        "decision_log.jsonl",
        "continuation_manifest.json",
    ):
        assert (auto / fname).exists(), f"Missing autonomous state artifact: {fname}"

    fig_dir = repo / "notebooks" / "assets" / "ear001"
    man = json.loads((fig_dir / "figure_provenance_manifest.json").read_text(encoding="utf-8"))
    assert man["n_figures"] == 12
    for entry in man["figures"]:
        fpath = fig_dir / entry["figure"]
        assert fpath.exists(), f"Missing figure: {entry['figure']}"
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch for {entry['figure']}"

