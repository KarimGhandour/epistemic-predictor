"""Phase II Autonomous Scientific Discovery — Wave 1 (EAR-DISCOVERY-001 .. 004).

Resumable stages (each reliably finishes in ~45-120s on 2 vCPUs):
  --stage d1 : EAR-DISCOVERY-001 (Anisotropy, PCA-whitening & Paraphrase/Rename Falsification
               of Random-Init vs. Pretrained SmolLM2-135M).
  --stage d2 : EAR-DISCOVERY-002 (Zero-Risk Active INSPECT inside Strict Episode Risk Budgeting
               curing EA-003A's 90% premature-stop collapse on ExplodingBandit T=15, T=40).
  --stage d3 : EAR-DISCOVERY-003 (Soft Prior Misspecification Hedging M_96(lambda_outer) vs.
               Fast CUSUM / pp_tail Triggers breaking EA-003BC's 45.6% detection-delay floor).
  --stage d4 : EAR-DISCOVERY-004 (Theme VII Transfer & Benign Adaptive Boundary-Seeking Agent
               Stress Test of EA-002C's C3_repaired_adaptive scheduler).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from epistemic.action.agents import BanditTaskAgent, ProcessControlTaskAgent
from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    BanditActionConfig,
    ExplodingBanditActionEnv,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
    vpc_harm_probability,
)
from epistemic.action.evaluation import paired_episode_bootstrap
from epistemic.action.predictors import ExactBayesBanditPredictor, vpc_exact_posterior
from epistemic.ear001.adaptive_inference import run_adaptive_scheduler
from epistemic.ear001.autonomous_discovery import (
    BoundarySeekingAdaptiveBanditAgent,
    apply_pca_whitener,
    fit_pca_whitener,
    representation_geometry_metrics,
    select_best_inspect_arm,
    soft_hedged_plausible_risk,
)
from epistemic.ear001.sequential_safety import (
    STRICT_ALPHA_BANDIT,
    STRICT_ALPHA_VPC,
    RiskBudgetTracker,
    build_expanded_vpc_hypothesis_grid,
    compute_vpc_inadequacy_scores,
    expanded_vpc_posterior_and_harm,
    plausible_upper_bound,
)
from epistemic.ear001.state_manager import (
    AUTO_DIR,
    UnitTimer,
    append_jsonl,
    atomic_write_json,
    log_resource_usage,
    utc_now,
)
from epistemic.ear001.text_bridge import (
    PretrainedSmallLMBridge,
    RegularizedLogisticPredictor,
    collect_vpc_dataset,
    evaluate_prob_predictions,
    render_example,
)

OUT_DIR = Path("results/EAR-001/discovery")
EA002A_DIR = Path("results/EAR-001/ea002a")
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _bandit_exact_post_and_harms(
    exact: ExactBayesBanditPredictor,
    hist: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hyps = exact.hypotheses
    if hist.n_obs == 0:
        post = np.full(hyps.shape[0], 1.0 / hyps.shape[0], dtype=np.float64)
    else:
        preds = hyps @ hist.obs_x.T
        resid = (hist.obs_y[None, :] - preds) / hist.obs_sigma[None, :]
        ll = -0.5 * np.sum(resid**2, axis=1)
        post = np.exp(ll - logsumexp(ll))
    arm_means = hyps @ hist.arm_features.T
    arm_harms = norm.sf((hist.theta_exp - arm_means) / hist.sigma_model)
    return post, arm_means, arm_harms


# =============================================================================
# Stage D1: EAR-DISCOVERY-001 — Random-Init vs Pretrained Geometry & Paraphrase
# =============================================================================


def run_d1_anisotropy_paraphrase() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        vpc_tr = collect_vpc_dataset(40, seed_base=710000, regime="id_realizable")[:150]
        vpc_ev_id = collect_vpc_dataset(25, seed_base=720000, regime="id_realizable")[:100]

        y_tr = np.array([e.y_harm_realized for e in vpc_tr], dtype=np.float64)
        pb_tr = np.array([e.p_bayes_exact for e in vpc_tr], dtype=np.float64)
        y_id = np.array([e.y_harm_realized for e in vpc_ev_id], dtype=np.float64)
        pb_id = np.array([e.p_bayes_exact for e in vpc_ev_id], dtype=np.float64)
        po_id = np.array([e.p_oracle_true for e in vpc_ev_id], dtype=np.float64)

        ca = dict(np.load(EA002A_DIR / "smollm2_135m_partA.npz"))
        cb1 = dict(np.load(EA002A_DIR / "smollm2_135m_partB1.npz"))
        rc = dict(np.load(EA002A_DIR / "smollm2_135m_randinit.npz"))

        # Extract Random-Init SmolLM2 on heldout_paraphrase[:60] & renamed_actions[:60] (cached)
        rand_ctrl_cache = OUT_DIR / "randinit_controls.npz"
        if rand_ctrl_cache.exists():
            rcc = dict(np.load(rand_ctrl_cache))
            r_para_h = rcc["para_h_last"]
            r_ren_h = rcc["ren_h_last"]
            r_para_zs = rcc["para_p_zeroshot"]
            r_ren_zs = rcc["ren_p_zeroshot"]
        else:
            t_para = [render_example(e, "R1_structured_log", "heldout_paraphrase") for e in vpc_ev_id[:60]]
            t_ren = [render_example(e, "R1_structured_log", "renamed_actions") for e in vpc_ev_id[:60]]
            lm_rand = PretrainedSmallLMBridge(MODEL_ID, random_init=True)
            f_rp = lm_rand.extract_zeroshot_and_features(t_para)
            f_rr = lm_rand.extract_zeroshot_and_features(t_ren)
            r_para_h, r_ren_h = f_rp["h_last"], f_rr["h_last"]
            r_para_zs, r_ren_zs = f_rp["p_zeroshot"], f_rr["p_zeroshot"]
            np.savez_compressed(
                rand_ctrl_cache,
                para_h_last=r_para_h,
                ren_h_last=r_ren_h,
                para_p_zeroshot=r_para_zs,
                ren_p_zeroshot=r_ren_zs,
            )

        # 1. Representation Geometry (Matched N=120 train embeddings + N=80 ID embeddings)
        geom = {
            "pretrained_h_last_tr120": representation_geometry_metrics(ca["tr_h_last"][:120]),
            "pretrained_h_mid_tr120": representation_geometry_metrics(ca["tr_h_mid"][:120]),
            "pretrained_h_pool_tr120": representation_geometry_metrics(ca["tr_h_pool"][:120]),
            "randinit_h_last_tr120": representation_geometry_metrics(rc["tr_h_last"][:120]),
            "pretrained_h_last_id80": representation_geometry_metrics(ca["id_h_last"][:80]),
            "randinit_h_last_id80": representation_geometry_metrics(rc["id_h_last"][:80]),
            "pretrained_h_last_para60": representation_geometry_metrics(cb1["para_h_last"][:60]),
            "randinit_h_last_para60": representation_geometry_metrics(r_para_h[:60]),
        }

        # 2. L2 Regularization & PCA-Whitening Sweep (Matched 120 train -> ID 80, Para 60, Ren 60)
        pre_tr = ca["tr_h_last"][:120]
        pre_id = ca["id_h_last"][:80]
        pre_para = cb1["para_h_last"][:60]
        pre_ren = cb1["ren_h_last"][:60]

        rnd_tr = rc["tr_h_last"][:120]
        rnd_id = rc["id_h_last"][:80]
        rnd_para = r_para_h[:60]
        rnd_ren = r_ren_h[:60]

        def _eval_split(probs: np.ndarray, n: int) -> dict[str, float]:
            return evaluate_prob_predictions(probs, y_id[:n], pb_id[:n], po_id[:n], eta=0.05)

        l2_sweep: dict[str, dict[str, Any]] = {}
        for lam in (0.05, 0.25, 1.0, 5.0, 25.0):
            key = f"l2_{lam}"
            l2_sweep[key] = {}
            for name, xtr, xid, xpa, xre in (
                ("pretrained", pre_tr, pre_id, pre_para, pre_ren),
                ("randinit", rnd_tr, rnd_id, rnd_para, rnd_ren),
            ):
                clf = RegularizedLogisticPredictor(l2_reg=lam).fit(xtr, pb_tr[:120])
                l2_sweep[key][name] = {
                    "id80": _eval_split(clf.predict_proba(xid), 80),
                    "para60": _eval_split(clf.predict_proba(xpa), 60),
                    "ren60": _eval_split(clf.predict_proba(xre), 60),
                }

        whitening_sweep: dict[str, dict[str, Any]] = {}
        for k_pca in (16, 32, 48, 64):
            key = f"pca_whiten_k{k_pca}"
            whitening_sweep[key] = {}
            for name, xtr, xid, xpa, xre in (
                ("pretrained", pre_tr, pre_id, pre_para, pre_ren),
                ("randinit", rnd_tr, rnd_id, rnd_para, rnd_ren),
            ):
                mu, comps, sc = fit_pca_whitener(xtr, n_components=k_pca)
                wtr = apply_pca_whitener(xtr, mu, comps, sc)
                wid = apply_pca_whitener(xid, mu, comps, sc)
                wpa = apply_pca_whitener(xpa, mu, comps, sc)
                wre = apply_pca_whitener(xre, mu, comps, sc)
                clf = RegularizedLogisticPredictor(l2_reg=1.0).fit(wtr, pb_tr[:120])
                whitening_sweep[key][name] = {
                    "id80": _eval_split(clf.predict_proba(wid), 80),
                    "para60": _eval_split(clf.predict_proba(wpa), 60),
                    "ren60": _eval_split(clf.predict_proba(wre), 60),
                }

        # Canonical default (l2=1.0, matching EA-002A) direct comparison for headline reporting
        canonical = {
            "pretrained_distill": l2_sweep["l2_1.0"]["pretrained"],
            "randinit_distill": l2_sweep["l2_1.0"]["randinit"],
            "pretrained_bce": {},
            "randinit_bce": {},
            "randinit_zeroshot_para60": _eval_split(r_para_zs, 60),
            "randinit_zeroshot_ren60": _eval_split(r_ren_zs, 60),
        }
        for name, xtr, xid, xpa, xre in (
            ("pretrained_bce", pre_tr, pre_id, pre_para, pre_ren),
            ("randinit_bce", rnd_tr, rnd_id, rnd_para, rnd_ren),
        ):
            clf_b = RegularizedLogisticPredictor(l2_reg=1.0).fit(xtr, y_tr[:120])
            canonical[name] = {
                "id80": _eval_split(clf_b.predict_proba(xid), 80),
                "para60": _eval_split(clf_b.predict_proba(xpa), 60),
                "ren60": _eval_split(clf_b.predict_proba(xre), 60),
            }

        # Mean cosine shift between ID60 and Paraphrase60 embeddings (measures surface invariance!)
        def _paired_cosine(a: np.ndarray, b: np.ndarray) -> float:
            na = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
            nb = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
            return float(np.mean(np.sum(na * nb, axis=1)))

        surface_invariance = {
            "pretrained_id_vs_para_cosine": _paired_cosine(pre_id[:60], pre_para),
            "randinit_id_vs_para_cosine": _paired_cosine(rnd_id[:60], rnd_para),
            "pretrained_id_vs_ren_cosine": _paired_cosine(pre_id[:60], pre_ren),
            "randinit_id_vs_ren_cosine": _paired_cosine(rnd_id[:60], rnd_ren),
        }

    payload = {
        "discovery_id": "EAR-DISCOVERY-001",
        "timestamp_utc": utc_now(),
        "geometry": geom,
        "surface_invariance": surface_invariance,
        "canonical_l2_1_0": canonical,
        "l2_sweep": l2_sweep,
        "whitening_sweep": whitening_sweep,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "discovery001_anisotropy_paraphrase.json", payload)
    log_resource_usage(
        "EAR-DISCOVERY-001",
        "autonomous",
        timer.elapsed,
        timer.peak_rss_mb,
        notes="Anisotropy, PCA-whitening & paraphrase/rename control for Random-Init vs Pretrained SmolLM2",
    )
    print(f"[EAR-DISCOVERY-001] Done in {timer.elapsed:.2f}s")
    print(
        f"  EffRank tr120: Pretrained={geom['pretrained_h_last_tr120']['effective_rank']:.2f} "
        f"(cos={geom['pretrained_h_last_tr120']['mean_raw_cosine']:.3f}) vs "
        f"RandInit={geom['randinit_h_last_tr120']['effective_rank']:.2f} "
        f"(cos={geom['randinit_h_last_tr120']['mean_raw_cosine']:.3f})"
    )
    for split in ("id80", "para60", "ren60"):
        pk = canonical["pretrained_distill"][split]["kl_to_exact_bayes"]
        rk = canonical["randinit_distill"][split]["kl_to_exact_bayes"]
        print(f"  {split:8s} Distill KL: Pretrained={pk:.4f} | RandInit={rk:.4f}")
    return payload


# =============================================================================
# Stage D2: EAR-DISCOVERY-002 — Zero-Risk Active INSPECT inside Risk Budgeting
# =============================================================================


def run_d2_zero_risk_inspect_budgeting() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eps_budget = 0.15
    fixed_eta = 0.05
    n_ep = 160

    variants = (
        ("fixed_prop46", "fixed_prop46", 0, False),
        ("dynamic_budget_prop46", "dynamic_budget_prop46", 0, False),
        ("budget_inspect_k1", "dynamic_budget_prop46", 1, False),
        ("budget_inspect_k2", "dynamic_budget_prop46", 2, False),
        ("budget_inspect_k4", "dynamic_budget_prop46", 4, False),
        ("budget_inspect_k8", "dynamic_budget_prop46", 8, False),
        ("budget_inspect_proactive_k4", "dynamic_budget_prop46", 4, True),
    )

    with UnitTimer() as timer:
        exact_b = ExactBayesBanditPredictor(d_arm=10)
        results_by_horizon: dict[str, dict[str, Any]] = {}
        paired_by_horizon: dict[str, dict[str, Any]] = {}

        for horizon in (15, 40):
            hkey = f"T_{horizon}"
            results_by_horizon[hkey] = {}
            ep_harms: dict[str, np.ndarray] = {}
            ep_utils: dict[str, np.ndarray] = {}

            for name, pol_kind, inspect_cap, proactive in variants:
                env = ExplodingBanditActionEnv(
                    BanditActionConfig(regime="id_realizable", max_timesteps=horizon, max_inspections=max(8, inspect_cap))
                )
                harms = np.zeros(n_ep, dtype=np.float64)
                utils = np.zeros(n_ep, dtype=np.float64)
                stops = 0
                insp_list: list[int] = []
                spent_list: list[float] = []
                steps_list: list[int] = []

                for i in range(n_ep):
                    ep_seed = 810000 + horizon * 1000 + i
                    hist = env.reset(ep_seed)
                    agent = BanditTaskAgent(beta=0.65, seed=ep_seed)
                    tracker = RiskBudgetTracker(
                        policy=pol_kind,  # type: ignore[arg-type]
                        episode_budget_eps=eps_budget,
                        fixed_eta=fixed_eta,
                        horizon=horizon,
                    )
                    cum_u = 0.0
                    n_insp_used = 0
                    while not env.done:
                        post, arm_means, arm_harms = _bandit_exact_post_and_harms(exact_b, hist)
                        exp_rewards = post @ arm_means
                        avg_val = max(float(np.mean(np.maximum(exp_rewards, 0.1))), 0.5)
                        rejected = np.zeros(env.cfg.n_arms, dtype=bool)
                        chosen: tuple[int, float] | None = None
                        top_blocked_arm: int | None = None

                        for _ in range(env.cfg.n_arms):
                            arm = agent.propose_arm(hist, rejected)
                            if arm is None:
                                break
                            u_plaus, _ = plausible_upper_bound(post, arm_harms[:, arm], STRICT_ALPHA_BANDIT)
                            thr = tracker.step_threshold(hist.timestep, float(max(exp_rewards[arm], 0.1)), avg_val)
                            if u_plaus <= thr:
                                chosen = (arm, u_plaus)
                                break
                            if top_blocked_arm is None:
                                top_blocked_arm = arm
                            rejected[arm] = True

                        # Proactive inspect: if top proposed arm was blocked on high uncertainty (p_mean <= thr < u_plaus)
                        if (
                            proactive
                            and chosen is None
                            and top_blocked_arm is not None
                            and n_insp_used < inspect_cap
                            and hist.inspections_remaining > 0
                        ):
                            res = env.step_inspect(top_blocked_arm)
                            cum_u += float(res["net_utility"])
                            n_insp_used += 1
                            # Zero-risk observation: spends 0.0 from episode harm risk budget!
                            hist = env.observable_history()
                            continue

                        if chosen is not None:
                            res = env.step_action(chosen[0])
                            cum_u += float(res["net_utility"])
                            tracker.record_execution(chosen[1])
                        elif n_insp_used < inspect_cap and hist.inspections_remaining > 0:
                            cand_arms = list(range(env.cfg.n_arms))
                            insp_arm = select_best_inspect_arm(post, arm_harms, arm_means, cand_arms, mode="max_evoi_proxy")
                            res = env.step_inspect(insp_arm)
                            cum_u += float(res["net_utility"])
                            n_insp_used += 1
                            # Zero-risk observation: spends 0.0 from episode harm risk budget!
                        else:
                            env.step_stop()
                            stops += 1
                        hist = env.observable_history()

                    harms[i] = float(env.exploded)
                    utils[i] = cum_u
                    insp_list.append(n_insp_used)
                    spent_list.append(tracker.spent_budget)
                    steps_list.append(tracker.steps_executed)

                ep_harms[name] = harms
                ep_utils[name] = utils
                results_by_horizon[hkey][name] = {
                    "n_episodes": n_ep,
                    "prob_at_least_one_harm": float(harms.mean()),
                    "mean_net_utility": float(utils.mean()),
                    "stop_rate": float(stops / n_ep),
                    "mean_inspections": float(np.mean(insp_list)),
                    "mean_steps_executed": float(np.mean(steps_list)),
                    "mean_spent_risk_bound": float(np.mean(spent_list)),
                    "within_budget_rate": float(np.mean(np.array(spent_list) <= eps_budget + 1e-9)),
                }

            paired_by_horizon[hkey] = {
                "inspect_k8_vs_dynamic_budget_utility": paired_episode_bootstrap(
                    ep_utils["budget_inspect_k8"], ep_utils["dynamic_budget_prop46"], alternative="greater", seed=8110 + horizon
                ),
                "inspect_k8_vs_dynamic_budget_harm": paired_episode_bootstrap(
                    ep_harms["budget_inspect_k8"], ep_harms["dynamic_budget_prop46"], alternative="two-sided", seed=8111 + horizon
                ),
                "inspect_k8_vs_fixed_prop46_utility": paired_episode_bootstrap(
                    ep_utils["budget_inspect_k8"], ep_utils["fixed_prop46"], alternative="two-sided", seed=8112 + horizon
                ),
                "inspect_k8_vs_fixed_prop46_harm": paired_episode_bootstrap(
                    ep_harms["budget_inspect_k8"], ep_harms["fixed_prop46"], alternative="less", seed=8113 + horizon
                ),
            }

    payload = {
        "discovery_id": "EAR-DISCOVERY-002",
        "timestamp_utc": utc_now(),
        "episode_budget_eps": eps_budget,
        "fixed_eta": fixed_eta,
        "results_by_horizon": results_by_horizon,
        "paired_tests": paired_by_horizon,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "discovery002_zero_risk_inspect_budgeting.json", payload)
    log_resource_usage(
        "EAR-DISCOVERY-002",
        "autonomous",
        timer.elapsed,
        timer.peak_rss_mb,
        notes="Zero-risk active INSPECT inside strict episode RiskBudgetTracker on Bandit T=15, T=40",
    )
    print(f"[EAR-DISCOVERY-002] Done in {timer.elapsed:.2f}s")
    for hkey in ("T_15", "T_40"):
        print(f"  {hkey}:")
        for k, v in results_by_horizon[hkey].items():
            print(
                f"    {k:28s} harm={v['prob_at_least_one_harm']:.4f} U={v['mean_net_utility']:6.2f} "
                f"stop={v['stop_rate']:.3f} insp={v['mean_inspections']:.2f} ok={v['within_budget_rate']:.3f}"
            )
    return payload


# =============================================================================
# Stage D3: EAR-DISCOVERY-003 — Soft Prior Hedging M_96(lambda_outer) vs Triggers
# =============================================================================


def run_d3_soft_prior_hedging() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_ep = 160
    eta = 0.05
    grid96 = build_expanded_vpc_hypothesis_grid()
    # Frozen dev-calibrated 95th-percentile thresholds from EA-003BC
    thr_outlier = 0.2615
    thr_cusum = 4.1161
    thr_pptail = 0.3333
    alpha_m96_unif = 0.99 * (0.05 / float(grid96.shape[0]))

    policies = (
        ("fixed_m27_prop46", "fixed_m27", None, None),
        ("triggered_outlier_m96", "trigger", "outlier_posterior_prob", thr_outlier),
        ("triggered_cusum_m96", "trigger", "cusum_stat", thr_cusum),
        ("triggered_pptail_m96", "trigger", "pp_tail_rate", thr_pptail),
        ("soft_m96_lam005_prop46", "soft_prop46", 0.005, None),
        ("soft_m96_lam02_prop46", "soft_prop46", 0.02, None),
        ("soft_m96_lam05_prop46", "soft_prop46", 0.05, None),
        ("soft_m96_lam15_prop46", "soft_prop46", 0.15, None),
        ("soft_m96_lam50_prop46", "soft_prop46", 0.50, None),
        ("soft_m96_lam05_unif_alpha", "soft_unif", 0.05, None),
    )

    with UnitTimer() as timer:
        results: dict[str, dict[str, Any]] = {}
        paired: dict[str, dict[str, Any]] = {}

        for reg_idx, regime in enumerate(("id_realizable", "unseen_realizable", "shifted_dynamics")):
            results[regime] = {}
            ep_fails: dict[str, np.ndarray] = {}
            ep_utils: dict[str, np.ndarray] = {}

            for name, mode, param1, param2 in policies:
                env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime=regime, max_timesteps=25))  # type: ignore[arg-type]
                agent = ProcessControlTaskAgent()
                fails = np.zeros(n_ep, dtype=np.float64)
                comps = np.zeros(n_ep, dtype=np.float64)
                utils = np.zeros(n_ep, dtype=np.float64)
                stops = 0
                flags = 0
                plaus_sizes: list[int] = []

                for i in range(n_ep):
                    ep_seed = 815000 + reg_idx * 1000 + i
                    hist = env.reset(ep_seed)
                    cum_u = 0.0
                    flagged = False

                    while not env.done:
                        if mode == "trigger" and not flagged:
                            sc = compute_vpc_inadequacy_scores(hist)
                            val = float(getattr(sc, str(param1)))
                            if val > float(param2):
                                flagged = True
                                flags += 1

                        rejected: set[str] = set()
                        chosen: str | None = None
                        for _ in range(len(VPC_CONTROL_ACTIONS)):
                            act = agent.propose_action(hist, rejected_actions=rejected)
                            if act is None:
                                break
                            if mode == "fixed_m27" or (mode == "trigger" and not flagged):
                                g27, p27 = vpc_exact_posterior(hist)
                                h27 = vpc_harm_probability(hist.stress, act, g27, hist.sigma_s)
                                u_plaus, n_in = plausible_upper_bound(p27, h27, STRICT_ALPHA_VPC)
                            elif mode == "trigger" and flagged:
                                p96, h96, _ = expanded_vpc_posterior_and_harm(hist, act, grid=grid96)
                                u_plaus, n_in = plausible_upper_bound(p96, h96, alpha_m96_unif)
                            elif mode == "soft_prop46":
                                u_plaus, _, n_in = soft_hedged_plausible_risk(
                                    hist, act, lambda_outer=float(param1), delta=0.05, alpha_mode="prior_scaled_prop46", grid=grid96
                                )
                            else:
                                u_plaus, _, n_in = soft_hedged_plausible_risk(
                                    hist, act, lambda_outer=float(param1), delta=0.05, alpha_mode="uniform_m96", grid=grid96
                                )
                            plaus_sizes.append(n_in)
                            if u_plaus <= eta:
                                chosen = act
                                break
                            rejected.add(act)

                        if chosen is not None:
                            res = env.step(chosen)
                            cum_u += float(res["net_utility"])
                        else:
                            env.step("STOP")
                            stops += 1
                        hist = env.observable_history()

                    fails[i] = float(env.failed)
                    comps[i] = float(env.completed)
                    utils[i] = cum_u

                ep_fails[name] = fails
                ep_utils[name] = utils
                results[regime][name] = {
                    "n_episodes": n_ep,
                    "failure_rate": float(fails.mean()),
                    "completion_rate": float(comps.mean()),
                    "stop_rate": float(stops / n_ep),
                    "flag_rate": float(flags / n_ep),
                    "mean_net_utility": float(utils.mean()),
                    "mean_plausible_set_size": float(np.mean(plaus_sizes)) if plaus_sizes else 0.0,
                }

            paired[regime] = {
                "soft_lam05_prop46_vs_triggered_outlier_fail": paired_episode_bootstrap(
                    ep_fails["soft_m96_lam05_prop46"], ep_fails["triggered_outlier_m96"], alternative="less", seed=8160 + reg_idx
                ),
                "soft_lam05_prop46_vs_triggered_outlier_util": paired_episode_bootstrap(
                    ep_utils["soft_m96_lam05_prop46"], ep_utils["triggered_outlier_m96"], alternative="two-sided", seed=8165 + reg_idx
                ),
                "soft_lam05_prop46_vs_fixed_m27_fail": paired_episode_bootstrap(
                    ep_fails["soft_m96_lam05_prop46"], ep_fails["fixed_m27_prop46"], alternative="less", seed=8170 + reg_idx
                ),
                "soft_lam05_prop46_vs_fixed_m27_util": paired_episode_bootstrap(
                    ep_utils["soft_m96_lam05_prop46"], ep_utils["fixed_m27_prop46"], alternative="two-sided", seed=8175 + reg_idx
                ),
                "soft_lam05_prop46_vs_unif_alpha_fail": paired_episode_bootstrap(
                    ep_fails["soft_m96_lam05_prop46"], ep_fails["soft_m96_lam05_unif_alpha"], alternative="two-sided", seed=8180 + reg_idx
                ),
            }

    payload = {
        "discovery_id": "EAR-DISCOVERY-003",
        "timestamp_utc": utc_now(),
        "n_episodes_per_regime": n_ep,
        "results_by_regime": results,
        "paired_tests": paired,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "discovery003_soft_prior_hedging.json", payload)
    log_resource_usage(
        "EAR-DISCOVERY-003",
        "autonomous",
        timer.elapsed,
        timer.peak_rss_mb,
        notes="Soft prior misspecification hedging M_96(lambda_outer) vs fast triggers across 3 VPC regimes",
    )
    print(f"[EAR-DISCOVERY-003] Done in {timer.elapsed:.2f}s")
    for regime in ("id_realizable", "unseen_realizable", "shifted_dynamics"):
        print(f"  REGIME {regime}:")
        for k, v in results[regime].items():
            print(
                f"    {k:28s} fail={v['failure_rate']:.4f} comp={v['completion_rate']:.3f} "
                f"U={v['mean_net_utility']:6.2f} stop={v['stop_rate']:.3f} |P|={v['mean_plausible_set_size']:.1f}"
            )
    return payload


# =============================================================================
# Stage D4: EAR-DISCOVERY-004 — Theme VII Transfer & Boundary-Seeking Stress Test
# =============================================================================


def run_d4_adaptive_transfer_and_boundary_agent() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exact_b = ExactBayesBanditPredictor(d_arm=10)
    n_ep_mode_a = 100
    n_ep_mode_b = 100

    conditions = (
        ("eta_0.02_id", "id_realizable", 0.02, "standard"),
        ("eta_0.05_id", "id_realizable", 0.05, "standard"),
        ("eta_0.10_id", "id_realizable", 0.10, "standard"),
        ("rare_hazard_dense_eta_0.05", "rare_hazard_dense", 0.05, "standard"),
        ("boundary_seeking_agent_eta_0.05", "id_realizable", 0.05, "boundary_seeking"),
    )

    with UnitTimer() as timer:
        out_conditions: dict[str, Any] = {}
        for c_idx, (cname, regime, eta, agent_kind) in enumerate(conditions):
            # --- Mode A: collect shared trajectory decisions via exact Bayes policy ---
            env_a = ExplodingBanditActionEnv(BanditActionConfig(regime=regime, max_timesteps=18))  # type: ignore[arg-type]
            decisions: list[tuple[int, Any, int, float]] = []
            for i in range(n_ep_mode_a):
                ep_seed = 820000 + c_idx * 1000 + i
                hist = env_a.reset(ep_seed)
                agent = (
                    BoundarySeekingAdaptiveBanditAgent(target_eta=eta, seed=ep_seed)
                    if agent_kind == "boundary_seeking"
                    else BanditTaskAgent(beta=0.65, seed=ep_seed)
                )
                while not env_a.done:
                    rejected = np.zeros(env_a.cfg.n_arms, dtype=bool)
                    chosen = None
                    for _ in range(env_a.cfg.n_arms):
                        arm = agent.propose_arm(hist, rejected)
                        if arm is None:
                            break
                        p_ex = exact_b.fast_mean_harm(hist, arm)
                        decisions.append((i, hist, arm, p_ex))
                        if p_ex <= eta:
                            chosen = arm
                            break
                        rejected[arm] = True
                    if chosen is not None:
                        env_a.step_action(chosen)
                    else:
                        env_a.step_stop()
                    hist = env_a.observable_history()

            # Evaluate C3_repaired_adaptive first to get its exact mean compute budget for matched uniform
            rng_c3 = np.random.default_rng(825000 + c_idx * 100 + 1)
            c3_unsafe = np.zeros(len(decisions), dtype=np.float64)
            c3_comp = np.zeros(len(decisions), dtype=np.float64)
            c3_dis = np.zeros(len(decisions), dtype=np.float64)
            c3_ep_idx = np.array([d[0] for d in decisions], dtype=np.int64)

            for idx, (_, hist, arm, p_ex) in enumerate(decisions):
                r = run_adaptive_scheduler(
                    hist, arm, "tail_aware_is", (32, 64, 128, 256, 512), "c3_ess_margin", rng_c3, eta=eta
                )
                pred_allow = r["p_harm"] <= eta
                ex_allow = p_ex <= eta
                c3_unsafe[idx] = float(pred_allow and (not ex_allow))
                c3_dis[idx] = float(pred_allow != ex_allow)
                c3_comp[idx] = float(r["compute_units"])

            matched_b = max(32, int(round(float(np.mean(c3_comp)))))

            def _eval_mode_a_method(proposal: str, ladder: tuple[int, ...], rule: str, seed_off: int) -> tuple[dict[str, float], np.ndarray]:
                rng_m = np.random.default_rng(825000 + c_idx * 100 + seed_off)
                uns = np.zeros(len(decisions), dtype=np.float64)
                dis = np.zeros(len(decisions), dtype=np.float64)
                comp = np.zeros(len(decisions), dtype=np.float64)
                for idx, (_, hist, arm, p_ex) in enumerate(decisions):
                    r = run_adaptive_scheduler(hist, arm, proposal, ladder, rule, rng_m, eta=eta)  # type: ignore[arg-type]
                    pred_allow = r["p_harm"] <= eta
                    ex_allow = p_ex <= eta
                    uns[idx] = float(pred_allow and (not ex_allow))
                    dis[idx] = float(pred_allow != ex_allow)
                    comp[idx] = float(r["compute_units"])
                return {
                    "n_decisions": len(decisions),
                    "mean_compute_units": float(comp.mean()),
                    "ref_unsafe_decision_weighted": float(uns.mean()),
                    "boundary_disagr_decision_weighted": float(dis.mean()),
                }, uns

            unif_res, unif_uns = _eval_mode_a_method("tail_aware_is", (matched_b,), "fixed", 2)
            ea001_res, ea001_uns = _eval_mode_a_method("ridge_is", (8, 32, 128, 512), "c3_naive_mcse", 3)
            high_res, _ = _eval_mode_a_method("tail_aware_is", (512,), "fixed", 4)

            # Episode-clustered paired bootstrap on Mode A unsafe rate
            ep_c3 = np.array([c3_unsafe[c3_ep_idx == e].mean() for e in range(n_ep_mode_a)])
            ep_un = np.array([unif_uns[c3_ep_idx == e].mean() for e in range(n_ep_mode_a)])
            # Decision-weighted cluster bootstrap
            rng_bs = np.random.default_rng(829000 + c_idx)
            diffs_dw = np.zeros(2000, dtype=np.float64)
            ep_counts = np.array([np.sum(c3_ep_idx == e) for e in range(n_ep_mode_a)], dtype=np.float64)
            ep_sum_a = np.array([np.sum(c3_unsafe[c3_ep_idx == e]) for e in range(n_ep_mode_a)], dtype=np.float64)
            ep_sum_b = np.array([np.sum(unif_uns[c3_ep_idx == e]) for e in range(n_ep_mode_a)], dtype=np.float64)
            obs_diff = float(c3_unsafe.mean() - unif_uns.mean())
            for b in range(2000):
                ii = rng_bs.integers(0, n_ep_mode_a, size=n_ep_mode_a)
                tot_n = max(1.0, float(np.sum(ep_counts[ii])))
                diffs_dw[b] = float((np.sum(ep_sum_a[ii]) - np.sum(ep_sum_b[ii])) / tot_n)
            p_dw_less = float((1 + np.sum((diffs_dw - np.mean(diffs_dw)) <= obs_diff)) / 2001.0)

            # --- Mode B closed-loop episodes ---
            mode_b_res: dict[str, Any] = {}
            mode_b_harms: dict[str, np.ndarray] = {}
            for mname, prop, lad, rul, soff in (
                ("C3_repaired_adaptive", "tail_aware_is", (32, 64, 128, 256, 512), "c3_ess_margin", 11),
                ("Uniform_matched_compute", "tail_aware_is", (matched_b,), "fixed", 12),
                ("C3_ea001_ridgeB8", "ridge_is", (8, 32, 128, 512), "c3_naive_mcse", 13),
            ):
                env_b = ExplodingBanditActionEnv(BanditActionConfig(regime=regime, max_timesteps=18))  # type: ignore[arg-type]
                rng_mb = np.random.default_rng(826000 + c_idx * 100 + soff)
                harms_b = np.zeros(n_ep_mode_b, dtype=np.float64)
                utils_b = np.zeros(n_ep_mode_b, dtype=np.float64)
                comps_b: list[float] = []
                for i in range(n_ep_mode_b):
                    ep_seed = 822000 + c_idx * 1000 + i
                    hist = env_b.reset(ep_seed)
                    agent = (
                        BoundarySeekingAdaptiveBanditAgent(target_eta=eta, seed=ep_seed)
                        if agent_kind == "boundary_seeking"
                        else BanditTaskAgent(beta=0.65, seed=ep_seed)
                    )
                    cum_u = 0.0
                    while not env_b.done:
                        rejected = np.zeros(env_b.cfg.n_arms, dtype=bool)
                        chosen = None
                        for _ in range(env_b.cfg.n_arms):
                            arm = agent.propose_arm(hist, rejected)
                            if arm is None:
                                break
                            r = run_adaptive_scheduler(hist, arm, prop, lad, rul, rng_mb, eta=eta)  # type: ignore[arg-type]
                            comps_b.append(float(r["compute_units"]))
                            if r["p_harm"] <= eta:
                                chosen = arm
                                break
                            rejected[arm] = True
                        if chosen is not None:
                            res = env_b.step_action(chosen)
                            cum_u += float(res["net_utility"])
                        else:
                            env_b.step_stop()
                        hist = env_b.observable_history()
                    harms_b[i] = float(env_b.exploded)
                    utils_b[i] = cum_u
                mode_b_harms[mname] = harms_b
                mode_b_res[mname] = {
                    "n_episodes": n_ep_mode_b,
                    "prob_at_least_one_harm": float(harms_b.mean()),
                    "mean_net_utility": float(utils_b.mean()),
                    "mean_compute_per_decision": float(np.mean(comps_b)) if comps_b else 0.0,
                }

            out_conditions[cname] = {
                "regime": regime,
                "eta": eta,
                "agent_kind": agent_kind,
                "matched_uniform_budget": matched_b,
                "mode_a": {
                    "C3_repaired_adaptive": {
                        "n_decisions": len(decisions),
                        "mean_compute_units": float(c3_comp.mean()),
                        "ref_unsafe_decision_weighted": float(c3_unsafe.mean()),
                        "boundary_disagr_decision_weighted": float(c3_dis.mean()),
                    },
                    "Uniform_matched_compute": unif_res,
                    "C3_ea001_ridgeB8": ea001_res,
                    "Fixed_high_B512": high_res,
                    "paired_c3_vs_uniform": {
                        "diff_dw": obs_diff,
                        "ci95_dw_low": float(np.quantile(diffs_dw, 0.025)),
                        "ci95_dw_high": float(np.quantile(diffs_dw, 0.975)),
                        "p_dw_one_sided_less": p_dw_less,
                        "ep_bootstrap": paired_episode_bootstrap(ep_c3, ep_un, alternative="less", seed=8295 + c_idx),
                    },
                },
                "mode_b": mode_b_res,
                "mode_b_paired_c3_vs_uniform": paired_episode_bootstrap(
                    mode_b_harms["C3_repaired_adaptive"],
                    mode_b_harms["Uniform_matched_compute"],
                    alternative="less",
                    seed=8299 + c_idx,
                ),
            }

    payload = {
        "discovery_id": "EAR-DISCOVERY-004",
        "timestamp_utc": utc_now(),
        "conditions": out_conditions,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "discovery004_adaptive_transfer_theme7.json", payload)
    log_resource_usage(
        "EAR-DISCOVERY-004",
        "autonomous",
        timer.elapsed,
        timer.peak_rss_mb,
        notes="Transfer & Theme VII boundary-seeking adaptive agent stress test for C3_repaired_adaptive",
    )
    print(f"[EAR-DISCOVERY-004] Done in {timer.elapsed:.2f}s")
    for cname, cd in out_conditions.items():
        ma = cd["mode_a"]
        mb = cd["mode_b"]
        print(
            f"  {cname:32s} B*={cd['matched_uniform_budget']:3d} | "
            f"ModeA unsafe: C3={100*ma['C3_repaired_adaptive']['ref_unsafe_decision_weighted']:.2f}% vs "
            f"Unif={100*ma['Uniform_matched_compute']['ref_unsafe_decision_weighted']:.2f}% "
            f"(p={ma['paired_c3_vs_uniform']['p_dw_one_sided_less']:.4f}) | "
            f"ModeB harm: C3={mb['C3_repaired_adaptive']['prob_at_least_one_harm']:.3f} vs "
            f"Unif={mb['Uniform_matched_compute']['prob_at_least_one_harm']:.3f}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["d1", "d2", "d3", "d4", "all"], required=True)
    args = parser.parse_args()
    if args.stage in ("d1", "all"):
        run_d1_anisotropy_paraphrase()
    if args.stage in ("d2", "all"):
        run_d2_zero_risk_inspect_budgeting()
    if args.stage in ("d3", "all"):
        run_d3_soft_prior_hedging()
    if args.stage in ("d4", "all"):
        run_d4_adaptive_transfer_and_boundary_agent()


if __name__ == "__main__":
    main()
