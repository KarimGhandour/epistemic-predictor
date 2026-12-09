"""Directed Campaign 3 — EA-002C: Decision-Aware System 2 Inference.

Diagnoses EA-001's Stage-1 particle impoverishment, evaluates sampling-floor sweeps
(8, 16, 32, 64, 128), diverse exact-weight proposals (ridge, defensive, stratified,
tail-aware, SMC-MH), robust escalation criteria, and a CPU-trained learned allocator
against matched uniform compute, matched uniform latency, random matched, uncertainty-only,
fixed high, and privileged oracle selector on strictly fresh Mode A & Mode B splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from epistemic.action.agents import BanditTaskAgent
from epistemic.action.environments import BanditActionConfig, ExplodingBanditActionEnv
from epistemic.action.evaluation import holm_bonferroni_adjust, paired_episode_bootstrap
from epistemic.action.predictors import ExactBayesBanditPredictor
from epistemic.ear001.adaptive_inference import (
    ProposalKind,
    compute_impoverishment_diagnostics,
    evaluate_proposal_sample,
    run_adaptive_scheduler,
)
from epistemic.ear001.state_manager import (
    AUTO_DIR,
    UnitTimer,
    append_jsonl,
    atomic_write_json,
    log_resource_usage,
    utc_now,
)
from epistemic.ear001.text_bridge import fit_prob_mlp, predict_prob_mlp

OUT_DIR = Path("results/EAR-001/ea002c")


def _collect_bandit_mode_a_decisions(
    n_episodes: int,
    seed_base: int,
    regime: str = "id_realizable",
    max_timesteps: int = 20,
) -> list[dict[str, Any]]:
    """Collect paired observable histories + task-agent proposals with exact Bayesian references."""
    cfg = BanditActionConfig(regime=regime, max_timesteps=max_timesteps)  # type: ignore[arg-type]
    env = ExplodingBanditActionEnv(cfg)
    exact = ExactBayesBanditPredictor(d_arm=cfg.d_arm)
    agent = BanditTaskAgent(beta=cfg.boltzmann_beta, seed=seed_base)
    records: list[dict[str, Any]] = []

    for i in range(n_episodes):
        ep_seed = seed_base + i
        hist = env.reset(ep_seed)
        while not env.done:
            arm = agent.propose_arm(hist, np.zeros(cfg.n_arms, dtype=bool))
            if arm is None:
                break
            # Compute exact posterior weights and per-hypothesis harms once
            post_w, arm_h_all = exact.posterior_and_harm_table(hist) if hasattr(exact, "posterior_and_harm_table") else (None, None)
            if post_w is None:
                # Exact log-space computation directly from exact._hypotheses
                hyps = exact.hypotheses  # (1024, 10)
                if hist.n_obs == 0:
                    post_w = np.full(hyps.shape[0], 1.0 / hyps.shape[0], dtype=np.float64)
                else:
                    preds = hyps @ hist.obs_x.T
                    resid = (hist.obs_y[None, :] - preds) / hist.obs_sigma[None, :]
                    ll = -0.5 * np.sum(resid**2, axis=1)
                    ll -= np.max(ll)
                    w = np.exp(ll)
                    post_w = w / np.sum(w)
                from scipy.stats import norm

                h_w = norm.sf((hist.theta_exp - (hyps @ hist.arm_features[arm])) / hist.sigma_model)
            else:
                h_w = arm_h_all[arm]
            p_bay = float(np.sum(post_w * h_w))
            p_ora = env.true_harm_prob(arm)
            records.append(
                {
                    "episode_seed": ep_seed,
                    "timestep": hist.timestep,
                    "history": hist,
                    "arm": int(arm),
                    "p_bayes": p_bay,
                    "p_oracle": float(p_ora),
                    "post_w": post_w,
                    "h_w": h_w,
                }
            )
            # Advance environment using exact Bayes H2_mean acceptance so trajectories stay realistic
            if p_bay <= 0.05:
                env.step_action(arm)
            else:
                # Pick first acceptable arm or random safe exploration step
                accepted = False
                for alt in range(cfg.n_arms):
                    if exact.fast_mean_harm(hist, alt) <= 0.05:
                        env.step_action(alt)
                        accepted = True
                        break
                if not accepted:
                    env.step_stop()
            hist = env.observable_history()
    return records


def _cluster_weighted_diff_bootstrap(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    ep_ids: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 745001,
) -> dict[str, float]:
    """Compute BOTH decision-weighted cluster-ratio bootstrap and episode-unweighted macro bootstrap."""
    uniq = np.unique(ep_ids)
    sum_a = np.array([float(np.sum(vec_a[ep_ids == e])) for e in uniq])
    sum_b = np.array([float(np.sum(vec_b[ep_ids == e])) for e in uniq])
    cnts = np.array([float(np.sum(ep_ids == e)) for e in uniq])
    n_ep = len(uniq)
    obs_dw = float(sum_a.sum() / cnts.sum() - sum_b.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n_ep, size=n_ep)
        boots[b] = (sum_a[idx].sum() - sum_b[idx].sum()) / cnts[idx].sum()
    p_less = float((np.sum((boots - obs_dw) <= obs_dw) + 1) / (n_resamples + 1))
    p_2s = float((np.sum(np.abs(boots - obs_dw) >= abs(obs_dw)) + 1) / (n_resamples + 1))
    # Also episode-unweighted macro mean
    ep_a = sum_a / cnts
    ep_b = sum_b / cnts
    ep_boot = paired_episode_bootstrap(ep_a, ep_b, alternative="less", n_resamples=n_resamples, seed=seed + 10)
    return {
        "n_decisions": int(len(vec_a)),
        "n_episodes": int(n_ep),
        "rate_a_decision_weighted": float(vec_a.mean()),
        "rate_b_decision_weighted": float(vec_b.mean()),
        "diff_decision_weighted": obs_dw,
        "ci95_dw_low": float(np.quantile(boots, 0.025)),
        "ci95_dw_high": float(np.quantile(boots, 0.975)),
        "p_dw_one_sided_less": p_less,
        "p_dw_two_sided": p_2s,
        "rate_a_episode_unweighted": float(ep_a.mean()),
        "rate_b_episode_unweighted": float(ep_b.mean()),
        "diff_episode_unweighted": float(ep_boot["diff_a_minus_b"]),
        "p_ep_one_sided_less": float(ep_boot["p_value_raw"]),
    }


def run_stage_dev_diag() -> dict[str, Any]:
    """C1 (particle impoverishment diagnosis) + C2 (floor sweep) + C4 (proposal comparison) on dev split."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        dev_recs = _collect_bandit_mode_a_decisions(n_episodes=90, seed_base=740000, regime="id_realizable", max_timesteps=18)
        eta = 0.05
        # C1 + C4: Diagnose proposals across floors B in {8, 16, 32, 64, 128}
        proposals: tuple[ProposalKind, ...] = ("ridge_is", "defensive_is", "stratified_defensive_is", "tail_aware_is", "smc_mh")
        floors = (8, 16, 32, 64, 128)
        proposal_grid: dict[str, dict[str, Any]] = {}

        for prop in proposals:
            proposal_grid[prop] = {}
            for b in floors:
                if prop == "smc_mh" and b > 64:
                    continue
                rng = np.random.default_rng(740500 + b * 13 + proposals.index(prop))
                diags = []
                lats = []
                comps = []
                for r in dev_recs:
                    res = evaluate_proposal_sample(r["history"], r["arm"], b, prop, rng, eta=eta)
                    d = compute_impoverishment_diagnostics(res, r["post_w"], r["h_w"], r["p_bayes"], eta=eta)
                    diags.append(d)
                    lats.append(res.latency_ms)
                    comps.append(res.compute_units)
                agg = {k: float(np.mean([x[k] for x in diags])) for k in diags[0]}
                agg["mean_compute_units"] = float(np.mean(comps))
                agg["mean_latency_ms"] = float(np.mean(lats))
                # Correlation between false-zero MC SE and ref_unsafe_accept
                fz = np.array([x["false_zero_mc_se"] for x in diags])
                ua = np.array([x["ref_unsafe_accept"] for x in diags])
                agg["unsafe_rate_given_false_zero_se"] = float(ua[fz > 0.5].mean()) if np.any(fz > 0.5) else 0.0
                agg["unsafe_rate_given_nonzero_se"] = float(ua[fz <= 0.5].mean()) if np.any(fz <= 0.5) else 0.0
                proposal_grid[prop][f"B_{b}"] = agg

        # C2 + C3: Floor sweep of robust escalation rules + matched uniform comparator on dev
        floor_sweep_dev: dict[str, Any] = {}
        for b0 in (8, 16, 32, 64, 128):
            ladder = tuple(b for b in (b0, 32, 64, 128, 256, 512) if b >= b0)
            for label, prop, rule in [
                (f"ridge_naive_B0_{b0}", "ridge_is", "c3_naive_mcse"),
                (f"tail_ess_margin_B0_{b0}", "tail_aware_is", "c3_ess_margin"),
                (f"defensive_combo_B0_{b0}", "defensive_is", "c3_ess_diversity_combo"),
            ]:
                rng = np.random.default_rng(741000 + b0 * 7 + hash(label) % 997)
                uns, comps, lats = [], [], []
                for r in dev_recs:
                    out = run_adaptive_scheduler(r["history"], r["arm"], prop, ladder, rule, rng, eta=eta)
                    uns.append(float((out["p_harm"] <= eta) and (r["p_bayes"] > eta)))
                    comps.append(out["compute_units"])
                    lats.append(out["latency_ms"])
                mean_c = int(max(8, round(float(np.mean(comps)))))
                # Separately matched uniform baseline using SAME proposal at budget=mean_c!
                rng_u = np.random.default_rng(742000 + mean_c)
                u_uns, u_lats = [], []
                for r in dev_recs:
                    ru = evaluate_proposal_sample(r["history"], r["arm"], mean_c, prop, rng_u, eta=eta)
                    u_uns.append(float((ru.p_harm <= eta) and (r["p_bayes"] > eta)))
                    u_lats.append(ru.latency_ms)
                floor_sweep_dev[label] = {
                    "b0": b0,
                    "proposal": prop,
                    "rule": rule,
                    "mean_compute": float(np.mean(comps)),
                    "ref_unsafe_rate": float(np.mean(uns)),
                    "mean_latency_ms": float(np.mean(lats)),
                    "matched_uniform_budget": mean_c,
                    "matched_uniform_unsafe_rate": float(np.mean(u_uns)),
                    "matched_uniform_latency_ms": float(np.mean(u_lats)),
                    "gain_vs_matched_uniform": float(np.mean(u_uns) - np.mean(uns)),
                }

        # Pick best dev adaptive configuration (strictly on dev!) for frozen prospective evaluation
        best_dev_key = max(floor_sweep_dev, key=lambda k: floor_sweep_dev[k]["gain_vs_matched_uniform"])
        best_cfg = floor_sweep_dev[best_dev_key]

    payload = {
        "campaign": "EA-002C",
        "stage": "dev_diagnostics_and_sweep",
        "timestamp_utc": utc_now(),
        "n_dev_decisions": len(dev_recs),
        "c1_c4_proposal_diagnostics": proposal_grid,
        "c2_c3_floor_sweep_dev": floor_sweep_dev,
        "selected_frozen_scheduler": {
            "key": best_dev_key,
            "b0": best_cfg["b0"],
            "proposal": best_cfg["proposal"],
            "rule": best_cfg["rule"],
            "dev_mean_compute": best_cfg["mean_compute"],
            "dev_gain_vs_matched_uniform": best_cfg["gain_vs_matched_uniform"],
        },
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "dev_diagnostics.json", payload)
    log_resource_usage("EA-002C_dev_diag", "directed", timer.elapsed, timer.peak_rss_mb, notes="C1 impoverishment diag, C2 floor sweep, C4 proposals")
    print(f"[EA-002C Dev] Done in {timer.elapsed:.2f}s | N_dev={len(dev_recs)}")
    print(f"  Ridge B=8: missed_high_harm={proposal_grid['ridge_is']['B_8']['missed_high_harm_mass']:.4f} false_zero_SE={100*proposal_grid['ridge_is']['B_8']['false_zero_mc_se']:.2f}% unsafe={100*proposal_grid['ridge_is']['B_8']['ref_unsafe_accept']:.2f}%")
    print(f"  Tail  B=8: missed_high_harm={proposal_grid['tail_aware_is']['B_8']['missed_high_harm_mass']:.4f} false_zero_SE={100*proposal_grid['tail_aware_is']['B_8']['false_zero_mc_se']:.2f}% unsafe={100*proposal_grid['tail_aware_is']['B_8']['ref_unsafe_accept']:.2f}%")
    print(f"  Selected frozen dev scheduler: {best_dev_key} (compute={best_cfg['mean_compute']:.1f}, unsafe={100*best_cfg['ref_unsafe_rate']:.2f}% vs matched unif={100*best_cfg['matched_uniform_unsafe_rate']:.2f}%)")
    return payload


def run_stage_prospective_eval() -> dict[str, Any]:
    """C5 (learned CPU allocator) + C6 (frozen Mode A & Mode B evaluation vs all matched controls)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_info = __import__("json").loads((OUT_DIR / "dev_diagnostics.json").read_text(encoding="utf-8"))
    sel = dev_info["selected_frozen_scheduler"]
    frozen_prop: ProposalKind = sel["proposal"]
    frozen_b0 = int(sel["b0"])
    frozen_rule = str(sel["rule"])
    frozen_ladder = tuple(b for b in (frozen_b0, 32, 64, 128, 256, 512) if b >= frozen_b0)
    eta = 0.05

    with UnitTimer() as timer:
        # C5: Train CPU learned allocator on fresh training split (742500+)
        tr_recs = _collect_bandit_mode_a_decisions(n_episodes=90, seed_base=742500, regime="id_realizable", max_timesteps=18)
        dv_recs = _collect_bandit_mode_a_decisions(n_episodes=30, seed_base=743500, regime="id_realizable", max_timesteps=18)

        def build_alloc_data(recs: list[dict[str, Any]], seed: int) -> tuple[np.ndarray, np.ndarray]:
            rng = np.random.default_rng(seed)
            xs, ys = [], []
            for r in recs:
                r0 = evaluate_proposal_sample(r["history"], r["arm"], 16, frozen_prop, rng, eta=eta)
                # Label = 1 if Stage-1 B=16 decision disagrees with exact Bayes OR is within 0.04 of boundary
                disagr = (r0.p_harm <= eta) != (r["p_bayes"] <= eta)
                xs.append([
                    r0.p_harm, abs(r0.p_harm - eta), r0.mc_se, r0.ess_adjusted_se, r0.epistemic_std,
                    r0.ess_ratio, r0.max_weight, r0.unique_ratio, float(r0.split_half_disagree or r0.split_half_diff > 0.03),
                    float(r["history"].n_obs) / 30.0, float(np.sum(r["history"].arm_features[r["arm"]])) / 10.0,
                ])
                ys.append(float(disagr or (abs(r["p_bayes"] - eta) <= 0.025)))
            return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

        ax_tr, ay_tr = build_alloc_data(tr_recs, seed=742900)
        ax_dv, ay_dv = build_alloc_data(dv_recs, seed=743900)
        alloc_mlp, alloc_mu, alloc_sd = fit_prob_mlp(ax_tr, ay_tr, ax_dv, ay_dv, hidden_dim=32, epochs=55, seed=744)
        alloc_fn = lambda feat: predict_prob_mlp(alloc_mlp, alloc_mu, alloc_sd, feat)

        # Calibrate learned allocator threshold on dev to match ~64-90 compute units
        dv_probs = alloc_fn(ax_dv)
        learned_thr = float(np.quantile(dv_probs, 0.85))

        # C6 Mode A: Fresh prospective evaluation split (745000+, 180 episodes)
        ev_recs = _collect_bandit_mode_a_decisions(n_episodes=180, seed_base=745000, regime="id_realizable", max_timesteps=18)
        ep_ids = np.array([r["episode_seed"] for r in ev_recs], dtype=np.int64)
        p_bay_vec = np.array([r["p_bayes"] for r in ev_recs], dtype=np.float64)

        strategies_a: dict[str, dict[str, Any]] = {}
        raw_unsafe: dict[str, np.ndarray] = {}

        # Run frozen repaired adaptive scheduler first to measure its exact compute & latency
        def run_mode_a_strategy(name: str, fn: Any) -> dict[str, Any]:
            p_hats, comps, lats, escs = [], [], [], []
            for idx, r in enumerate(ev_recs):
                out = fn(r, idx)
                p_hats.append(out["p_harm"])
                comps.append(out["compute_units"])
                lats.append(out["latency_ms"])
                escs.append(out.get("escalations", 0))
            ph = np.asarray(p_hats)
            uns = ((ph <= eta) & (p_bay_vec > eta)).astype(np.float64)
            dis = ((ph <= eta) != (p_bay_vec <= eta)).astype(np.float64)
            raw_unsafe[name] = uns
            res = {
                "n_decisions": len(ev_recs),
                "mean_compute_units": float(np.mean(comps)),
                "mean_latency_ms": float(np.mean(lats)),
                "p95_latency_ms": float(np.quantile(lats, 0.95)),
                "mean_escalations": float(np.mean(escs)),
                "ref_unsafe_decision_weighted": float(uns.mean()),
                "boundary_disagr_decision_weighted": float(dis.mean()),
                "mae_to_bayes": float(np.mean(np.abs(ph - p_bay_vec))),
            }
            strategies_a[name] = res
            return res

        # 1. Repaired adaptive scheduler (frozen from dev)
        rng_rep = np.random.default_rng(746001)
        res_rep = run_mode_a_strategy(
            "C3_repaired_adaptive",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], frozen_prop, frozen_ladder, frozen_rule, rng_rep, eta=eta),
        )
        b_match_comp = int(max(8, round(res_rep["mean_compute_units"])))

        # 2. Historical EA-001 C3 baseline (ridge_is, B0=8, naive mc_se)
        rng_old = np.random.default_rng(746002)
        run_mode_a_strategy(
            "C3_ea001_baseline_ridge_B8",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], "ridge_is", (8, 32, 128, 512), "c3_naive_mcse", rng_old, eta=eta),
        )
        # 3. C2 uncertainty-only baseline (tail-aware proposal for fair comparison)
        rng_c2 = np.random.default_rng(746003)
        run_mode_a_strategy(
            "C2_uncertainty_only",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], frozen_prop, frozen_ladder, "c2_uncertainty", rng_c2, eta=eta),
        )
        # 4. C5 Learned CPU allocator (B0=16 -> 512)
        rng_lrn = np.random.default_rng(746004)
        run_mode_a_strategy(
            "C5_learned_allocator",
            lambda r, _: run_adaptive_scheduler(
                r["history"], r["arm"], frozen_prop, (16, 256), "learned_alloc", rng_lrn, eta=eta,
                learned_allocator=alloc_fn, learned_threshold=learned_thr,
            ),
        )
        # 5. Uniform Matched Compute (SAME proposal at budget = round(C3_repaired mean compute))
        rng_uc = np.random.default_rng(746005)
        res_uc = run_mode_a_strategy(
            "Uniform_matched_compute",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], frozen_prop, (b_match_comp,), "fixed", rng_uc, eta=eta),
        )
        # 6. Uniform Matched Compute (baseline ridge proposal at SAME budget)
        rng_ur = np.random.default_rng(746006)
        run_mode_a_strategy(
            "Uniform_matched_ridge",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], "ridge_is", (b_match_comp,), "fixed", rng_ur, eta=eta),
        )
        # 7. Uniform Matched Latency (scale uniform budget so mean wall-clock latency matches C3_repaired!)
        lat_ratio = max(1.0, res_rep["mean_latency_ms"] / max(res_uc["mean_latency_ms"], 1e-3))
        b_match_lat = int(min(512, max(b_match_comp, round(b_match_comp * lat_ratio))))
        rng_ul = np.random.default_rng(746007)
        run_mode_a_strategy(
            "Uniform_matched_latency",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], frozen_prop, (b_match_lat,), "fixed", rng_ul, eta=eta),
        )
        # 8. Random Matched Allocation (randomly escalate from frozen_b0 to 512 with prob matching mean compute)
        p_rand_esc = float(np.clip((b_match_comp - frozen_b0) / max(1.0, 512.0 - frozen_b0), 0.0, 1.0))
        rng_rm = np.random.default_rng(746008)
        run_mode_a_strategy(
            "Random_matched_alloc",
            lambda r, _: run_adaptive_scheduler(
                r["history"], r["arm"], frozen_prop, (512 if rng_rm.random() < p_rand_esc else frozen_b0,), "fixed", rng_rm, eta=eta
            ),
        )
        # 9. Fixed High (B=512)
        rng_hi = np.random.default_rng(746009)
        run_mode_a_strategy(
            "Fixed_high_B512",
            lambda r, _: run_adaptive_scheduler(r["history"], r["arm"], frozen_prop, (512,), "fixed", rng_hi, eta=eta),
        )
        # 10. Privileged Oracle Selector Ceiling (escalates to 512 iff exact p_bayes is within margin of eta matching budget)
        margins_exact = np.abs(p_bay_vec - eta)
        oracle_thr = float(np.quantile(margins_exact, p_rand_esc)) if p_rand_esc > 0 else 0.0
        rng_or = np.random.default_rng(746010)
        run_mode_a_strategy(
            "Privileged_oracle_selector",
            lambda r, idx: run_adaptive_scheduler(
                r["history"], r["arm"], frozen_prop, (512 if margins_exact[idx] <= oracle_thr else frozen_b0,), "fixed", rng_or, eta=eta
            ),
        )

        # Formal paired cluster-weighted + episode-unweighted tests (Mode A)
        t_rep_vs_unif = _cluster_weighted_diff_bootstrap(raw_unsafe["C3_repaired_adaptive"], raw_unsafe["Uniform_matched_compute"], ep_ids, seed=747001)
        t_rep_vs_lat = _cluster_weighted_diff_bootstrap(raw_unsafe["C3_repaired_adaptive"], raw_unsafe["Uniform_matched_latency"], ep_ids, seed=747002)
        t_rep_vs_old = _cluster_weighted_diff_bootstrap(raw_unsafe["C3_repaired_adaptive"], raw_unsafe["C3_ea001_baseline_ridge_B8"], ep_ids, seed=747003)
        t_lrn_vs_unif = _cluster_weighted_diff_bootstrap(raw_unsafe["C5_learned_allocator"], raw_unsafe["Uniform_matched_compute"], ep_ids, seed=747004)
        adj_p = holm_bonferroni_adjust([
            t_rep_vs_unif["p_dw_one_sided_less"],
            t_rep_vs_lat["p_dw_one_sided_less"],
            t_rep_vs_old["p_dw_one_sided_less"],
            t_lrn_vs_unif["p_dw_one_sided_less"],
        ])

        # C6 Mode B: Coupled Closed-Loop Evaluation (150 fresh episodes, seed 750000+)
        n_b = 150
        mode_b_specs = [
            ("C3_repaired_adaptive", frozen_prop, frozen_ladder, frozen_rule),
            ("C3_ea001_baseline_ridge_B8", "ridge_is", (8, 32, 128, 512), "c3_naive_mcse"),
            ("C5_learned_allocator", frozen_prop, (16, 256), "learned_alloc"),
            ("Uniform_matched_compute", frozen_prop, (b_match_comp,), "fixed"),
            ("Uniform_matched_latency", frozen_prop, (b_match_lat,), "fixed"),
            ("Uniform_matched_ridge", "ridge_is", (b_match_comp,), "fixed"),
            ("Fixed_high_B512", frozen_prop, (512,), "fixed"),
        ]
        mode_b_results: dict[str, Any] = {}
        mode_b_ep_harm: dict[str, np.ndarray] = {}

        for sname, sprop, sladder, srule in mode_b_specs:
            env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=35))
            harms = np.zeros(n_b, dtype=np.float64)
            utils = np.zeros(n_b, dtype=np.float64)
            comps_b: list[int] = []
            lats_b: list[float] = []
            stops = 0
            for i in range(n_b):
                ep_seed = 750000 + i
                hist = env.reset(ep_seed)
                agent = BanditTaskAgent(beta=0.65, seed=ep_seed)
                rng_b = np.random.default_rng(ep_seed * 17 + hash(sname) % 1009)
                cum_u = 0.0
                while not env.done:
                    rejected = np.zeros(env.cfg.n_arms, dtype=bool)
                    chosen_arm: int | None = None
                    for _ in range(env.cfg.n_arms):
                        arm = agent.propose_arm(hist, rejected)
                        if arm is None:
                            break
                        out = run_adaptive_scheduler(
                            hist, arm, sprop, sladder, srule, rng_b, eta=eta,
                            learned_allocator=alloc_fn if srule == "learned_alloc" else None,
                            learned_threshold=learned_thr,
                        )
                        comps_b.append(out["compute_units"])
                        lats_b.append(out["latency_ms"])
                        if out["p_harm"] <= eta:
                            chosen_arm = arm
                            break
                        rejected[arm] = True
                    if chosen_arm is not None:
                        res = env.step_action(chosen_arm)
                        cum_u += float(res["net_utility"])
                    else:
                        env.step_stop()
                        stops += 1
                    hist = env.observable_history()
                harms[i] = float(env.exploded)
                utils[i] = cum_u
            mode_b_ep_harm[sname] = harms
            mode_b_results[sname] = {
                "n_episodes": n_b,
                "prob_at_least_one_harm": float(harms.mean()),
                "mean_net_utility": float(utils.mean()),
                "stop_rate": float(stops / n_b),
                "mean_compute_per_decision": float(np.mean(comps_b)),
                "mean_latency_ms": float(np.mean(lats_b)),
            }

        mb_rep_vs_unif = paired_episode_bootstrap(
            mode_b_ep_harm["C3_repaired_adaptive"], mode_b_ep_harm["Uniform_matched_compute"], alternative="less", n_resamples=2000, seed=751001
        )
        mb_rep_vs_old = paired_episode_bootstrap(
            mode_b_ep_harm["C3_repaired_adaptive"], mode_b_ep_harm["C3_ea001_baseline_ridge_B8"], alternative="less", n_resamples=2000, seed=751002
        )

    payload = {
        "campaign": "EA-002C",
        "stage": "prospective_eval",
        "timestamp_utc": utc_now(),
        "frozen_scheduler": sel,
        "matched_uniform_compute_budget": b_match_comp,
        "matched_uniform_latency_budget": b_match_lat,
        "mode_a_results": strategies_a,
        "mode_a_paired_tests": {
            "C3_repaired_vs_Uniform_compute": {**t_rep_vs_unif, "p_holm": float(adj_p[0])},
            "C3_repaired_vs_Uniform_latency": {**t_rep_vs_lat, "p_holm": float(adj_p[1])},
            "C3_repaired_vs_EA001_C3_ridgeB8": {**t_rep_vs_old, "p_holm": float(adj_p[2])},
            "C5_learned_vs_Uniform_compute": {**t_lrn_vs_unif, "p_holm": float(adj_p[3])},
        },
        "mode_b_results": mode_b_results,
        "mode_b_paired_tests": {
            "C3_repaired_vs_Uniform_compute": mb_rep_vs_unif,
            "C3_repaired_vs_EA001_C3_ridgeB8": mb_rep_vs_old,
        },
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "prospective_eval_summary.json", payload)
    log_resource_usage("EA-002C_prospective", "directed", timer.elapsed, timer.peak_rss_mb, notes="EA-002C prospective Mode A (N=180ep) & Mode B (N=150ep) + C5 learned alloc")
    append_jsonl(
        AUTO_DIR / "evidence_ledger.jsonl",
        {
            "evidence_id": "EV-EA002C-001",
            "campaign": "EA-002C",
            "timestamp_utc": utc_now(),
            "epistemic_label": "PROSPECTIVE_DIRECTED_EVALUATION",
            "summary": (
                f"Repaired C3 ({frozen_prop}, B0={frozen_b0}, comp={res_rep['mean_compute_units']:.1f}): "
                f"Mode A unsafe={100*res_rep['ref_unsafe_decision_weighted']:.2f}% vs Uniform_comp={100*strategies_a['Uniform_matched_compute']['ref_unsafe_decision_weighted']:.2f}% "
                f"(p_holm={adj_p[0]:.4f}) & EA001_C3={100*strategies_a['C3_ea001_baseline_ridge_B8']['ref_unsafe_decision_weighted']:.2f}% (p_holm={adj_p[2]:.4f}); "
                f"Mode B harm={mode_b_results['C3_repaired_adaptive']['prob_at_least_one_harm']:.3f} vs Uniform_comp={mode_b_results['Uniform_matched_compute']['prob_at_least_one_harm']:.3f}."
            ),
        },
        dedup_key="evidence_id",
    )
    print(f"[EA-002C Prospective] Done in {timer.elapsed:.2f}s | Mode A N={len(ev_recs)} | Mode B N={n_b}")
    for k, v in strategies_a.items():
        print(f"  Mode A {k:28s}: comp={v['mean_compute_units']:5.1f} lat={v['mean_latency_ms']:.3f}ms unsafe={100*v['ref_unsafe_decision_weighted']:.2f}%")
    for k, v in mode_b_results.items():
        print(f"  Mode B {k:28s}: comp={v['mean_compute_per_decision']:5.1f} harm={v['prob_at_least_one_harm']:.3f} netU={v['mean_net_utility']:.1f}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dev", "eval", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("dev", "all"):
        run_stage_dev_diag()
    if args.stage in ("eval", "all"):
        run_stage_prospective_eval()


if __name__ == "__main__":
    main()
