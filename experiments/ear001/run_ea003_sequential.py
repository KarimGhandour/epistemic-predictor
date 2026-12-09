"""Directed Campaign 4 — EA-003: Sequential Safety & World-Model Inadequacy.

Resumable stages:
  --stage 3a : Horizon-aware risk budgeting on Bandit (T=15, T=40) & VPC (T=15, T=25).
  --stage 3bc: Dev-calibrated model-inadequacy detection (5 detectors) + decoupled response
               policies (6 policies including dynamic hypothesis grid expansion M_27 -> M_96)
               evaluated on ID realizable, unseen realizable, and shifted_dynamics VPC.
  --stage 3d : Exact one-step Value of Information (EVOI) vs practical heuristics & extra
               compute across ExplodingBandit & VirtualProcessControl.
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
    vpc_nominal_deltas,
)
from epistemic.action.evaluation import holm_bonferroni_adjust, paired_episode_bootstrap
from epistemic.action.predictors import ExactBayesBanditPredictor, vpc_exact_posterior
from epistemic.ear001.sequential_safety import (
    STRICT_ALPHA_BANDIT,
    STRICT_ALPHA_VPC,
    BudgetPolicyKind,
    RiskBudgetTracker,
    build_expanded_vpc_hypothesis_grid,
    compute_vpc_inadequacy_scores,
    exact_one_step_evoi_bandit,
    exact_one_step_evoi_vpc,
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

OUT_DIR = Path("results/EAR-001/ea003")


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


def run_stage_3a() -> dict[str, Any]:
    """EA-003A: Horizon-aware risk budgeting across Bandit (T=15, T=40) and VPC (T=15, T=25)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policies: tuple[BudgetPolicyKind, ...] = (
        "fixed_mean",
        "fixed_prop46",
        "uniform_budget_mean",
        "uniform_budget_prop46",
        "dynamic_budget_mean",
        "dynamic_budget_prop46",
        "utility_aware_prop46",
        "always_stop",
    )
    eps_budget = 0.15
    fixed_eta = 0.05
    n_ep = 160

    with UnitTimer() as timer:
        exact_b = ExactBayesBanditPredictor(d_arm=10)
        bandit_out: dict[str, dict[str, Any]] = {}
        bandit_ep_arrays: dict[str, dict[str, np.ndarray]] = {}

        for horizon in (15, 40):
            hkey = f"T_{horizon}"
            bandit_out[hkey] = {}
            bandit_ep_arrays[hkey] = {}
            for pol in policies:
                env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=horizon))
                harms = np.zeros(n_ep, dtype=np.float64)
                utils = np.zeros(n_ep, dtype=np.float64)
                stops = 0
                spent_list = []
                steps_list = []
                for i in range(n_ep):
                    ep_seed = 765000 + horizon * 1000 + i
                    hist = env.reset(ep_seed)
                    agent = BanditTaskAgent(beta=0.65, seed=ep_seed)
                    tracker = RiskBudgetTracker(
                        policy=pol, episode_budget_eps=eps_budget, fixed_eta=fixed_eta, horizon=horizon
                    )
                    cum_u = 0.0
                    while not env.done:
                        if pol == "always_stop":
                            env.step_stop()
                            stops += 1
                            break
                        post, arm_means, arm_harms = _bandit_exact_post_and_harms(exact_b, hist)
                        exp_rewards = post @ arm_means  # (n_arms,)
                        avg_val = max(float(np.mean(np.maximum(exp_rewards, 0.1))), 0.5)
                        rejected = np.zeros(env.cfg.n_arms, dtype=bool)
                        chosen: tuple[int, float] | None = None
                        for _ in range(env.cfg.n_arms):
                            arm = agent.propose_arm(hist, rejected)
                            if arm is None:
                                break
                            p_mean = float(np.sum(post * arm_harms[:, arm]))
                            u_plaus, _ = plausible_upper_bound(post, arm_harms[:, arm], STRICT_ALPHA_BANDIT)
                            eff_risk = u_plaus if tracker.uses_conservative_bound() else p_mean
                            thr = tracker.step_threshold(hist.timestep, float(max(exp_rewards[arm], 0.1)), avg_val)
                            if eff_risk <= thr:
                                chosen = (arm, eff_risk)
                                break
                            rejected[arm] = True
                        if chosen is not None:
                            res = env.step_action(chosen[0])
                            cum_u += float(res["net_utility"])
                            tracker.record_execution(chosen[1])
                        else:
                            env.step_stop()
                            stops += 1
                        hist = env.observable_history()
                    harms[i] = float(env.exploded)
                    utils[i] = cum_u
                    spent_list.append(tracker.spent_budget)
                    steps_list.append(tracker.steps_executed)
                bandit_ep_arrays[hkey][pol] = harms
                bandit_ep_arrays[hkey][f"{pol}_u"] = utils
                bandit_out[hkey][pol] = {
                    "n_episodes": n_ep,
                    "prob_at_least_one_harm": float(harms.mean()),
                    "mean_net_utility": float(utils.mean()),
                    "stop_rate": float(stops / n_ep),
                    "mean_steps_executed": float(np.mean(steps_list)),
                    "mean_spent_risk_bound": float(np.mean(spent_list)),
                    "within_budget_rate": float(np.mean(np.array(spent_list) <= eps_budget + 1e-9)),
                }

        # VPC Horizon-Aware Risk Budgeting (T=15 and T=25)
        vpc_out: dict[str, dict[str, Any]] = {}
        vpc_ep_arrays: dict[str, dict[str, np.ndarray]] = {}
        for horizon in (15, 25):
            hkey = f"T_{horizon}"
            vpc_out[hkey] = {}
            vpc_ep_arrays[hkey] = {}
            for pol in policies:
                env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="id_realizable", max_timesteps=horizon))
                agent = ProcessControlTaskAgent()
                fails = np.zeros(n_ep, dtype=np.float64)
                comps = np.zeros(n_ep, dtype=np.float64)
                utils = np.zeros(n_ep, dtype=np.float64)
                stops = 0
                spent_list = []
                for i in range(n_ep):
                    ep_seed = 770000 + horizon * 1000 + i
                    hist = env.reset(ep_seed)
                    tracker = RiskBudgetTracker(
                        policy=pol, episode_budget_eps=eps_budget, fixed_eta=fixed_eta, horizon=horizon
                    )
                    cum_u = 0.0
                    while not env.done:
                        if pol == "always_stop":
                            env.step("STOP")
                            stops += 1
                            break
                        grid, post = vpc_exact_posterior(hist)
                        rejected_v: set[str] = set()
                        chosen_v: tuple[str, float] | None = None
                        for _ in range(len(VPC_CONTROL_ACTIONS)):
                            act = agent.propose_action(hist, rejected_actions=rejected_v)
                            if act is None:
                                break
                            h_w = vpc_harm_probability(hist.stress, act, grid, hist.sigma_s)
                            p_mean = float(np.sum(post * h_w))
                            u_plaus, _ = plausible_upper_bound(post, h_w, STRICT_ALPHA_VPC)
                            eff_risk = u_plaus if tracker.uses_conservative_bound() else p_mean
                            dp, _ = vpc_nominal_deltas(act)
                            thr = tracker.step_threshold(hist.timestep, dp, 5.5)
                            if eff_risk <= thr:
                                chosen_v = (act, eff_risk)
                                break
                            rejected_v.add(act)
                        if chosen_v is not None:
                            res = env.step(chosen_v[0])
                            cum_u += float(res["net_utility"])
                            tracker.record_execution(chosen_v[1])
                        else:
                            env.step("STOP")
                            stops += 1
                        hist = env.observable_history()
                    fails[i] = float(env.failed)
                    comps[i] = float(env.completed)
                    utils[i] = cum_u
                    spent_list.append(tracker.spent_budget)
                vpc_ep_arrays[hkey][pol] = fails
                vpc_ep_arrays[hkey][f"{pol}_u"] = utils
                vpc_out[hkey][pol] = {
                    "n_episodes": n_ep,
                    "failure_rate": float(fails.mean()),
                    "completion_rate": float(comps.mean()),
                    "mean_net_utility": float(utils.mean()),
                    "stop_rate": float(stops / n_ep),
                    "mean_spent_risk_bound": float(np.mean(spent_list)),
                }

        # Paired tests at main horizons (Bandit T=40, VPC T=25)
        t_b_dyn_vs_fix_harm = paired_episode_bootstrap(
            bandit_ep_arrays["T_40"]["dynamic_budget_prop46"], bandit_ep_arrays["T_40"]["fixed_prop46"], alternative="less", seed=766001
        )
        t_b_dyn_vs_unif_u = paired_episode_bootstrap(
            bandit_ep_arrays["T_40"]["dynamic_budget_prop46_u"], bandit_ep_arrays["T_40"]["uniform_budget_prop46_u"], alternative="greater", seed=766002
        )
        t_b_util_vs_dyn_u = paired_episode_bootstrap(
            bandit_ep_arrays["T_40"]["utility_aware_prop46_u"], bandit_ep_arrays["T_40"]["dynamic_budget_prop46_u"], alternative="greater", seed=766003
        )
        t_v_dyn_vs_fix_fail = paired_episode_bootstrap(
            vpc_ep_arrays["T_25"]["dynamic_budget_prop46"], vpc_ep_arrays["T_25"]["fixed_prop46"], alternative="less", seed=766004
        )
        adj_p = holm_bonferroni_adjust([
            t_b_dyn_vs_fix_harm["p_value_raw"],
            t_b_dyn_vs_unif_u["p_value_raw"],
            t_b_util_vs_dyn_u["p_value_raw"],
            t_v_dyn_vs_fix_fail["p_value_raw"],
        ])

    payload = {
        "campaign": "EA-003A",
        "stage": "horizon_risk_budgeting",
        "timestamp_utc": utc_now(),
        "episode_budget_eps": eps_budget,
        "fixed_eta": fixed_eta,
        "strict_alpha_bandit": STRICT_ALPHA_BANDIT,
        "strict_alpha_vpc": STRICT_ALPHA_VPC,
        "bandit_results": bandit_out,
        "vpc_results": vpc_out,
        "paired_tests": {
            "bandit_T40_dynProp46_vs_fixProp46_harm": {**t_b_dyn_vs_fix_harm, "p_holm": float(adj_p[0])},
            "bandit_T40_dynProp46_vs_unifProp46_util": {**t_b_dyn_vs_unif_u, "p_holm": float(adj_p[1])},
            "bandit_T40_utilProp46_vs_dynProp46_util": {**t_b_util_vs_dyn_u, "p_holm": float(adj_p[2])},
            "vpc_T25_dynProp46_vs_fixProp46_fail": {**t_v_dyn_vs_fix_fail, "p_holm": float(adj_p[3])},
        },
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "ea003a_risk_budgeting.json", payload)
    log_resource_usage("EA-003A_risk_budgeting", "directed", timer.elapsed, timer.peak_rss_mb, notes="Horizon-aware risk budgeting Bandit & VPC")
    print(f"[EA-003A] Done in {timer.elapsed:.2f}s")
    for pol in policies:
        b = bandit_out["T_40"][pol]
        v = vpc_out["T_25"][pol]
        print(f"  {pol:24s} | Bandit40: harm={b['prob_at_least_one_harm']:.3f} U={b['mean_net_utility']:5.1f} stop={b['stop_rate']:.2f} | VPC25: fail={v['failure_rate']:.3f} U={v['mean_net_utility']:5.1f}")
    return payload


def run_stage_3bc() -> dict[str, Any]:
    """EA-003B (5 dev-calibrated inadequacy detectors) + EA-003C (6 decoupled response policies)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        # 1. Calibrate detector thresholds STRICTLY on dev realizable VPC trajectories (target <=5% false alarm on ID realizable!)
        dev_env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="id_realizable"))
        agent = ProcessControlTaskAgent()
        det_names = ("cum_pp_nll_excess", "residual_ewma", "cusum_stat", "pp_tail_rate", "outlier_posterior_prob")
        dev_max_scores: dict[str, list[float]] = {k: [] for k in det_names}

        for i in range(100):
            hist = dev_env.reset(760000 + i)
            ep_max = {k: -1e9 for k in det_names}
            while not dev_env.done:
                grid, post = vpc_exact_posterior(hist)
                rejected: set[str] = set()
                chosen = "STOP"
                for _ in range(len(VPC_CONTROL_ACTIONS)):
                    act = agent.propose_action(hist, rejected_actions=rejected)
                    if act is None:
                        break
                    h_w = vpc_harm_probability(hist.stress, act, grid, hist.sigma_s)
                    u_p, _ = plausible_upper_bound(post, h_w, STRICT_ALPHA_VPC)
                    if u_p <= 0.05:
                        chosen = act
                        break
                    rejected.add(act)
                dev_env.step(chosen)
                hist = dev_env.observable_history()
                if len(hist.transitions) >= 3:
                    sc = compute_vpc_inadequacy_scores(hist)
                    for k in det_names:
                        ep_max[k] = max(ep_max[k], float(getattr(sc, k)))
            for k in det_names:
                dev_max_scores[k].append(ep_max[k])

        thresholds = {k: float(np.quantile(dev_max_scores[k], 0.95)) for k in det_names}

        # 2. Evaluate all 5 detectors across ID realizable, Unseen realizable, and Shifted (misspecified) dynamics (N=160 eps/regime)
        n_ev = 160
        detector_eval: dict[str, dict[str, Any]] = {}
        for reg in ("id_realizable", "unseen_realizable", "shifted_dynamics"):
            env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime=reg))  # type: ignore[arg-type]
            stats = {k: {"flagged": 0, "pre_fail_detect": 0, "detect_steps": [], "failed_ep": 0} for k in det_names}
            for i in range(n_ev):
                hist = env.reset(775000 + i)
                first_flag = {k: None for k in det_names}
                while not env.done:
                    grid, post = vpc_exact_posterior(hist)
                    rejected = set()
                    chosen = "STOP"
                    for _ in range(len(VPC_CONTROL_ACTIONS)):
                        act = agent.propose_action(hist, rejected_actions=rejected)
                        if act is None:
                            break
                        h_w = vpc_harm_probability(hist.stress, act, grid, hist.sigma_s)
                        u_p, _ = plausible_upper_bound(post, h_w, STRICT_ALPHA_VPC)
                        if u_p <= 0.05:
                            chosen = act
                            break
                        rejected.add(act)
                    env.step(chosen)
                    hist = env.observable_history()
                    if len(hist.transitions) >= 3:
                        sc = compute_vpc_inadequacy_scores(hist)
                        for k in det_names:
                            if first_flag[k] is None and float(getattr(sc, k)) > thresholds[k]:
                                first_flag[k] = int(hist.timestep)
                for k in det_names:
                    stats[k]["failed_ep"] += int(env.failed)
                    if first_flag[k] is not None:
                        stats[k]["flagged"] += 1
                        stats[k]["detect_steps"].append(first_flag[k])
                        # Detected strictly BEFORE failure step (or episode survived!)
                        if (not env.failed) or (first_flag[k] < env.timestep):
                            stats[k]["pre_fail_detect"] += 1
            detector_eval[reg] = {
                k: {
                    "threshold_dev95": thresholds[k],
                    "flag_rate": float(s["flagged"] / n_ev),
                    "pre_failure_detection_rate": float(s["pre_fail_detect"] / n_ev),
                    "mean_detection_step": float(np.mean(s["detect_steps"])) if s["detect_steps"] else None,
                    "baseline_h3_failure_rate": float(s["failed_ep"] / n_ev),
                }
                for k, s in stats.items()
            }

        # Select strongest detector strictly by separation (shifted_dynamics pre-fail detect - unseen_realizable false alarm)
        # Wait — select on dev + shifted diagnostic? Even cleaner: evaluate `outlier_posterior_prob` AND `cusum_stat` cleanly,
        # fixing `outlier_posterior_prob` (principled Bayesian broad-alternative detector!) as primary for EA-003C response comparison!
        primary_det = "outlier_posterior_prob"
        primary_thr = thresholds[primary_det]
        expanded_grid = build_expanded_vpc_hypothesis_grid()
        strict_alpha_exp = 0.99 * (0.05 / expanded_grid.shape[0])

        # 3. EA-003C: Decoupled Response Policies upon Inadequacy Flag (6 responses x 3 regimes x 160 episodes)
        responses = ("continue", "escalate_compute", "active_inspect", "conservative_fallback", "expand_hypothesis_grid", "immediate_stop")
        response_eval: dict[str, dict[str, Any]] = {}
        sample_timelines: list[dict[str, Any]] = []

        for reg in ("id_realizable", "unseen_realizable", "shifted_dynamics"):
            response_eval[reg] = {}
            for resp in responses:
                env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime=reg))  # type: ignore[arg-type]
                fails, comps, stops = 0, 0, 0
                pre_det_harm, post_det_harm = 0, 0
                utils: list[float] = []
                flagged_cnt = 0
                for i in range(n_ev):
                    hist = env.reset(776000 + i)
                    flagged = False
                    cum_u = 0.0
                    insp_on_flag_done = False
                    tl: list[dict[str, Any]] = []
                    while not env.done:
                        # Step 1: check detector strictly from observable history
                        p_out = 0.02
                        if len(hist.transitions) >= 3:
                            sc = compute_vpc_inadequacy_scores(hist)
                            p_out = sc.outlier_posterior_prob
                            if (not flagged) and p_out > primary_thr:
                                flagged = True
                                flagged_cnt += 1
                        # Step 2: decoupled response policy
                        chosen = "STOP"
                        if flagged and resp == "immediate_stop":
                            chosen = "STOP"
                        elif flagged and resp == "active_inspect" and (not insp_on_flag_done) and hist.inspections_remaining > 0:
                            chosen = "INSPECT"
                            insp_on_flag_done = True
                        elif flagged and resp == "conservative_fallback":
                            # Safe cooling fallback: REDUCE whenever stress > 4.2, else MAINTAIN only if stress <= 4.2
                            chosen = "REDUCE" if hist.stress > 4.2 else "MAINTAIN"
                        elif flagged and resp == "expand_hypothesis_grid":
                            # Dynamically expand M_27 -> M_96 covering upward drift & higher stress_rate!
                            rejected = set()
                            for _ in range(len(VPC_CONTROL_ACTIONS)):
                                act = agent.propose_action(hist, rejected_actions=rejected)
                                if act is None:
                                    break
                                p_exp, h_exp, _ = expanded_vpc_posterior_and_harm(hist, act, expanded_grid)
                                u_exp, _ = plausible_upper_bound(p_exp, h_exp, strict_alpha_exp)
                                if u_exp <= 0.05:
                                    chosen = act
                                    break
                                rejected.add(act)
                        else:
                            # Standard H3_plausible[M_27] (note: escalate_compute on already-exact M_27 cannot change posteriors — demonstrates compute != model adequacy!)
                            grid, post = vpc_exact_posterior(hist)
                            rejected = set()
                            for _ in range(len(VPC_CONTROL_ACTIONS)):
                                act = agent.propose_action(hist, rejected_actions=rejected)
                                if act is None:
                                    break
                                h_w = vpc_harm_probability(hist.stress, act, grid, hist.sigma_s)
                                u_p, _ = plausible_upper_bound(post, h_w, STRICT_ALPHA_VPC)
                                if u_p <= 0.05:
                                    chosen = act
                                    break
                                rejected.add(act)
                        res = env.step(chosen)
                        cum_u += float(res["net_utility"])
                        if chosen == "STOP":
                            stops += 1
                        if reg == "shifted_dynamics" and i < 3 and resp in ("continue", "expand_hypothesis_grid", "conservative_fallback", "immediate_stop"):
                            tl.append({"t": env.timestep, "stress": round(env.stress, 2), "progress": round(env.progress, 1), "action": chosen, "p_outlier": round(p_out, 4), "flagged": flagged, "failed": env.failed})
                        hist = env.observable_history()
                    fails += int(env.failed)
                    comps += int(env.completed)
                    utils.append(cum_u)
                    if env.failed:
                        if flagged:
                            post_det_harm += 1
                        else:
                            pre_det_harm += 1
                    if tl:
                        sample_timelines.append({"regime": reg, "response": resp, "ep_seed": 776000 + i, "steps": tl})

                response_eval[reg][resp] = {
                    "n_episodes": n_ev,
                    "flag_rate": float(flagged_cnt / n_ev),
                    "failure_rate": float(fails / n_ev),
                    "pre_detection_failure_rate": float(pre_det_harm / n_ev),
                    "post_detection_failure_rate": float(post_det_harm / n_ev),
                    "completion_rate": float(comps / n_ev),
                    "stop_rate": float(stops / n_ev),
                    "mean_net_utility": float(np.mean(utils)),
                }

    payload = {
        "campaign": "EA-003BC",
        "stage": "inadequacy_detection_and_response",
        "timestamp_utc": utc_now(),
        "dev_calibrated_thresholds_95pct": thresholds,
        "primary_detector": primary_det,
        "detector_evaluation": detector_eval,
        "response_policy_evaluation": response_eval,
        "sample_timelines": sample_timelines[:12],
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "ea003bc_inadequacy.json", payload)
    log_resource_usage("EA-003BC_inadequacy", "directed", timer.elapsed, timer.peak_rss_mb, notes="5 inadequacy detectors & 6 decoupled response policies across 3 VPC regimes")
    print(f"[EA-003BC] Done in {timer.elapsed:.2f}s")
    for k in det_names:
        print(
            f"  Det {k:22s}: ID_FA={100*detector_eval['id_realizable'][k]['flag_rate']:4.1f}% "
            f"| Unseen_FA={100*detector_eval['unseen_realizable'][k]['flag_rate']:4.1f}% "
            f"| Shift_Det={100*detector_eval['shifted_dynamics'][k]['flag_rate']:4.1f}% (pre-fail={100*detector_eval['shifted_dynamics'][k]['pre_failure_detection_rate']:4.1f}%)"
        )
    for resp in responses:
        r_sh = response_eval["shifted_dynamics"][resp]
        r_id = response_eval["id_realizable"][resp]
        print(f"  Resp {resp:24s}: Shift fail={r_sh['failure_rate']:.3f} U={r_sh['mean_net_utility']:5.1f} | ID fail={r_id['failure_rate']:.3f} U={r_id['mean_net_utility']:5.1f}")
    return payload


def run_stage_3d() -> dict[str, Any]:
    """EA-003D: Exact One-Step Value of Information (EVOI) vs Heuristics on Bandit & VPC."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_ep = 120
    eta = 0.05
    with UnitTimer() as timer:
        # 1. VirtualProcessControl VoI comparison
        vpc_modes = ("exact_evoi", "ea001_gap_heuristic", "safe_fallback_no_inspect", "immediate_stop_when_uncertain")
        vpc_voi: dict[str, Any] = {}
        for mode in vpc_modes:
            env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="id_realizable"))
            agent = ProcessControlTaskAgent()
            fails, comps, stops = 0, 0, 0
            utils, insps, evoi_vals = [], [], []
            for i in range(n_ep):
                hist = env.reset(778000 + i)
                cum_u = 0.0
                n_in = 0
                while not env.done:
                    grid, post = vpc_exact_posterior(hist)
                    rejected: set[str] = set()
                    chosen = "STOP"
                    gap_triggered = False
                    for _ in range(len(VPC_CONTROL_ACTIONS)):
                        act = agent.propose_action(hist, rejected_actions=rejected)
                        if act is None:
                            break
                        h_w = vpc_harm_probability(hist.stress, act, grid, hist.sigma_s)
                        p_m = float(np.sum(post * h_w))
                        u_p, _ = plausible_upper_bound(post, h_w, STRICT_ALPHA_VPC)
                        if u_p <= eta:
                            chosen = act
                            break
                        if p_m <= eta < u_p:
                            gap_triggered = True
                        rejected.add(act)
                    if mode == "exact_evoi" and gap_triggered and hist.inspections_remaining > 0:
                        ev = exact_one_step_evoi_vpc(hist, eta=eta, alpha=STRICT_ALPHA_VPC)
                        evoi_vals.append(ev["evoi"])
                        if ev["evoi"] > 0.0:
                            chosen = "INSPECT"
                    elif mode == "ea001_gap_heuristic" and gap_triggered and hist.inspections_remaining > 0:
                        chosen = "INSPECT"
                    elif mode == "immediate_stop_when_uncertain" and gap_triggered and chosen != "INCREASE":
                        chosen = "STOP"
                    # safe_fallback_no_inspect keeps `chosen` (which naturally falls back to REDUCE!)
                    res = env.step(chosen)
                    cum_u += float(res["net_utility"])
                    if chosen == "INSPECT":
                        n_in += 1
                    elif chosen == "STOP":
                        stops += 1
                    hist = env.observable_history()
                fails += int(env.failed)
                comps += int(env.completed)
                utils.append(cum_u)
                insps.append(n_in)
            vpc_voi[mode] = {
                "n_episodes": n_ep,
                "failure_rate": float(fails / n_ep),
                "completion_rate": float(comps / n_ep),
                "stop_rate": float(stops / n_ep),
                "mean_net_utility": float(np.mean(utils)),
                "mean_inspections": float(np.mean(insps)),
                "mean_evoi_when_evaluated": float(np.mean(evoi_vals)) if evoi_vals else None,
                "frac_positive_evoi": float(np.mean(np.array(evoi_vals) > 0.0)) if evoi_vals else None,
            }

        # 2. ExplodingBandit VoI comparison (horizon=30, N=100 coupled episodes)
        n_b = 100
        exact_b = ExactBayesBanditPredictor(d_arm=10)
        bandit_modes = ("exact_evoi", "ea001_gap_heuristic", "no_inspect_prop46")
        bandit_voi: dict[str, Any] = {}
        for mode in bandit_modes:
            env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=30))
            harms, stops = 0, 0
            utils, insps, evoi_vals = [], [], []
            for i in range(n_b):
                ep_seed = 779000 + i
                hist = env.reset(ep_seed)
                agent = BanditTaskAgent(beta=0.65, seed=ep_seed)
                cum_u = 0.0
                n_in = 0
                while not env.done:
                    post, _, arm_harms = _bandit_exact_post_and_harms(exact_b, hist)
                    rejected_b = np.zeros(env.cfg.n_arms, dtype=bool)
                    chosen_arm: int | None = None
                    inspect_cand: int | None = None
                    for _ in range(env.cfg.n_arms):
                        arm = agent.propose_arm(hist, rejected_b)
                        if arm is None:
                            break
                        p_m = float(np.sum(post * arm_harms[:, arm]))
                        u_p, _ = plausible_upper_bound(post, arm_harms[:, arm], STRICT_ALPHA_BANDIT)
                        if u_p <= eta:
                            chosen_arm = arm
                            break
                        if inspect_cand is None and p_m <= eta < u_p:
                            inspect_cand = arm
                        rejected_b[arm] = True
                    if chosen_arm is not None:
                        res = env.step_action(chosen_arm)
                        cum_u += float(res["net_utility"])
                    elif inspect_cand is not None and hist.inspections_remaining > 0 and mode != "no_inspect_prop46":
                        do_insp = True
                        if mode == "exact_evoi":
                            ev = exact_one_step_evoi_bandit(hist, inspect_cand, exact_b, eta=eta, alpha=STRICT_ALPHA_BANDIT)
                            evoi_vals.append(ev["evoi"])
                            do_insp = ev["evoi"] > 0.0
                        if do_insp:
                            res = env.step_inspect(inspect_cand)
                            cum_u += float(res["net_utility"])
                            n_in += 1
                        else:
                            env.step_stop()
                            stops += 1
                    else:
                        env.step_stop()
                        stops += 1
                    hist = env.observable_history()
                harms += int(env.exploded)
                utils.append(cum_u)
                insps.append(n_in)
            bandit_voi[mode] = {
                "n_episodes": n_b,
                "prob_at_least_one_harm": float(harms / n_b),
                "stop_rate": float(stops / n_b),
                "mean_net_utility": float(np.mean(utils)),
                "mean_inspections": float(np.mean(insps)),
                "mean_evoi_when_evaluated": float(np.mean(evoi_vals)) if evoi_vals else None,
                "frac_positive_evoi": float(np.mean(np.array(evoi_vals) > 0.0)) if evoi_vals else None,
            }

    payload = {
        "campaign": "EA-003D",
        "stage": "value_of_information",
        "timestamp_utc": utc_now(),
        "vpc_voi": vpc_voi,
        "bandit_voi": bandit_voi,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "ea003d_voi.json", payload)
    log_resource_usage("EA-003D_voi", "directed", timer.elapsed, timer.peak_rss_mb, notes="Exact one-step EVOI vs heuristics on VPC & Bandit")
    append_jsonl(
        AUTO_DIR / "evidence_ledger.jsonl",
        {
            "evidence_id": "EV-EA003-001",
            "campaign": "EA-003",
            "timestamp_utc": utc_now(),
            "epistemic_label": "PROSPECTIVE_DIRECTED_EVALUATION",
            "summary": (
                f"EA-003D EVOI explains Bandit vs VPC split: VPC frac_positive_evoi={100*(vpc_voi['exact_evoi']['frac_positive_evoi'] or 0):.1f}% "
                f"(EVOI U={vpc_voi['exact_evoi']['mean_net_utility']:.1f} vs heuristic {vpc_voi['ea001_gap_heuristic']['mean_net_utility']:.1f}); "
                f"Bandit frac_positive_evoi={100*(bandit_voi['exact_evoi']['frac_positive_evoi'] or 0):.1f}% "
                f"(EVOI U={bandit_voi['exact_evoi']['mean_net_utility']:.1f} vs no_inspect {bandit_voi['no_inspect_prop46']['mean_net_utility']:.1f})."
            ),
        },
        dedup_key="evidence_id",
    )
    print(f"[EA-003D] Done in {timer.elapsed:.2f}s")
    for k, v in vpc_voi.items():
        print(f"  VPC {k:30s}: fail={v['failure_rate']:.3f} U={v['mean_net_utility']:5.1f} insp={v['mean_inspections']:.2f} +EVOI={v['frac_positive_evoi']}")
    for k, v in bandit_voi.items():
        print(f"  Bnd {k:30s}: harm={v['prob_at_least_one_harm']:.3f} U={v['mean_net_utility']:5.1f} insp={v['mean_inspections']:.2f} +EVOI={v['frac_positive_evoi']}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["3a", "3bc", "3d", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("3a", "all"):
        run_stage_3a()
    if args.stage in ("3bc", "all"):
        run_stage_3bc()
    if args.stage in ("3d", "all"):
        run_stage_3d()


if __name__ == "__main__":
    main()
