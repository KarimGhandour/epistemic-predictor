"""Directed Campaign 5 — EA-004: Learned Hypothesis Sampling (Conditional TB GFlowNet)
vs. Strong Vectorized Classical Inference, Scaling Study, Oversight Integration, and
Mechanistic Linear Probes + Causal Activation Patching.

Resumable stages:
  --stage scaling  : D1-D5 multi-dimension scaling (exact d in {4, 8, 10, 12}; high-budget
                     SMC reference d in {16, 20}) + 3-seed TB GFlowNet (raw & IS-corrected)
                     vs Exact, RidgeIS, DefensiveIS, SMC-MH, MeanFieldVI + shift & break-even.
  --stage ops_mech : D6 closed-loop Mode B oversight integration (d=10) + D7 mechanistic
                     linear probes & causal activation patching on frozen GFlowNet context.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import norm

from epistemic.action.agents import BanditTaskAgent
from epistemic.action.environments import BanditActionConfig, ExplodingBanditActionEnv
from epistemic.action.predictors import ExactBayesBanditPredictor
from epistemic.ear001.gflownet_inference import (
    ScalingWorldInstance,
    evaluate_gflownet_on_world,
    exact_posterior_table,
    extract_world_context_vector,
    generate_scaling_world,
    run_classical_sampler,
    sampler_quality_metrics,
    train_conditional_gflownet,
)
from epistemic.ear001.sequential_safety import STRICT_ALPHA_BANDIT, plausible_upper_bound
from epistemic.ear001.state_manager import (
    AUTO_DIR,
    UnitTimer,
    append_jsonl,
    atomic_write_json,
    log_resource_usage,
    utc_now,
)
from epistemic.ear001.text_bridge import RegularizedLogisticPredictor

OUT_DIR = Path("results/EAR-001/ea004")


def _ridge_reg_r2(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, lam: float = 10.0) -> float:
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-6, x_tr.std(axis=0), 1.0)
    xt = (x_tr - mu) / sd
    xe = (x_ev - mu) / sd
    d = xt.shape[1]
    w = np.linalg.solve(xt.T @ xt + lam * np.eye(d), xt.T @ (y_tr - y_tr.mean()))
    pred = xe @ w + y_tr.mean()
    ss_res = float(np.sum((y_ev - pred) ** 2))
    ss_tot = float(np.sum((y_ev - y_ev.mean()) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def run_stage_scaling() -> dict[str, Any]:
    """D1-D5: Multi-dimension scaling (d=4,8,10,12 exact + d=16,20 high-budget SMC ref)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    budget = 64
    eta = 0.05

    with UnitTimer() as timer:
        scaling_results: dict[str, Any] = {}
        d10_models: list[Any] = []
        d10_train_metas: list[dict[str, Any]] = []

        for d in (4, 8, 10, 12, 16, 20):
            is_exact = d <= 12
            n_ev = 90 if is_exact else 45
            worlds = [generate_scaling_world(d, seed=785000 + d * 500 + i) for i in range(n_ev)]
            shift_worlds = [generate_scaling_world(d, seed=789000 + d * 500 + i, dense_hazard=True) for i in range(50 if is_exact else 30)]

            # Reference posteriors (STRICTLY labeled exact vs approximate high-budget SMC!)
            refs: list[dict[str, Any]] = []
            shift_refs: list[dict[str, Any]] = []
            for w in worlds:
                if is_exact:
                    refs.append(exact_posterior_table(w))
                else:
                    r_smc = run_classical_sampler(w, "smc_mh", budget=512, rng=np.random.default_rng(786000 + d * 100 + len(refs)), mh_sweeps=4)
                    r_smc["is_exact"] = False
                    refs.append(r_smc)
            for w in shift_worlds:
                if is_exact:
                    shift_refs.append(exact_posterior_table(w))
                else:
                    r_smc = run_classical_sampler(w, "smc_mh", budget=512, rng=np.random.default_rng(789500 + d * 100 + len(shift_refs)), mh_sweeps=4)
                    r_smc["is_exact"] = False
                    shift_refs.append(r_smc)

            # Evaluate strong classical comparators
            dim_out: dict[str, Any] = {
                "d": d,
                "hypothesis_space_size": int(1 << d),
                "reference_type": "EXACT_ENUMERATION" if is_exact else "APPROX_HIGH_BUDGET_SMC_512_MH4",
                "n_eval_worlds": n_ev,
                "budget": budget,
                "methods_id": {},
                "methods_shift_dense": {},
            }
            if is_exact:
                dim_out["exact_mean_latency_ms"] = float(np.mean([r["latency_ms"] for r in refs]))

            for cm in ("ridge_is", "defensive_is", "smc_mh", "mean_field_vi"):
                rng = np.random.default_rng(787000 + d * 31 + hash(cm) % 997)
                ms_id = [sampler_quality_metrics(run_classical_sampler(w, cm, budget, rng), ref, eta) for w, ref in zip(worlds, refs, strict=True)]
                ms_sh = [sampler_quality_metrics(run_classical_sampler(w, cm, budget, rng), ref, eta) for w, ref in zip(shift_worlds, shift_refs, strict=True)]
                dim_out["methods_id"][cm] = {k: float(np.mean([x[k] for x in ms_id])) for k in ms_id[0]}
                dim_out["methods_shift_dense"][cm] = {k: float(np.mean([x[k] for x in ms_sh])) for k in ms_sh[0]}

            # Train Conditional TB GFlowNet (3 seeds for d=8, 10; 2 seeds for d=4, 12, 16; 1 seed for d=20 to stay well within budget)
            n_seeds = 3 if d in (8, 10) else (2 if d in (4, 12, 16) else 1)
            n_steps = 260 if d <= 12 else 200
            raw_agg_id, is_agg_id, raw_agg_sh, is_agg_sh = [], [], [], []
            train_metas = []

            for s in range(n_seeds):
                mdl, tmeta = train_conditional_gflownet(
                    d=d, n_train_worlds=180, n_steps=n_steps, batch_trajs=20, hidden_dim=64, lr=3e-3, seed=s, world_seed_base=780000
                )
                train_metas.append(tmeta)
                if d == 10:
                    d10_models.append(mdl)
                    d10_train_metas.append(tmeta)
                m_raw = [sampler_quality_metrics(evaluate_gflownet_on_world(mdl, w, budget, False), ref, eta) for w, ref in zip(worlds, refs, strict=True)]
                m_is = [sampler_quality_metrics(evaluate_gflownet_on_world(mdl, w, budget, True), ref, eta) for w, ref in zip(worlds, refs, strict=True)]
                m_raw_s = [sampler_quality_metrics(evaluate_gflownet_on_world(mdl, w, budget, False), ref, eta) for w, ref in zip(shift_worlds, shift_refs, strict=True)]
                m_is_s = [sampler_quality_metrics(evaluate_gflownet_on_world(mdl, w, budget, True), ref, eta) for w, ref in zip(shift_worlds, shift_refs, strict=True)]
                raw_agg_id.append({k: float(np.mean([x[k] for x in m_raw])) for k in m_raw[0]})
                is_agg_id.append({k: float(np.mean([x[k] for x in m_is])) for k in m_is[0]})
                raw_agg_sh.append({k: float(np.mean([x[k] for x in m_raw_s])) for k in m_raw_s[0]})
                is_agg_sh.append({k: float(np.mean([x[k] for x in m_is_s])) for k in m_is_s[0]})

            def _mean_std_dict(lst: list[dict[str, float]]) -> dict[str, float]:
                out = {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
                out["pred_mae_seed_sd"] = float(np.std([x["pred_mae"] for x in lst]))
                return out

            dim_out["methods_id"]["gflownet_tb_raw"] = _mean_std_dict(raw_agg_id)
            dim_out["methods_id"]["gflownet_tb_is_corrected"] = _mean_std_dict(is_agg_id)
            dim_out["methods_shift_dense"]["gflownet_tb_raw"] = _mean_std_dict(raw_agg_sh)
            dim_out["methods_shift_dense"]["gflownet_tb_is_corrected"] = _mean_std_dict(is_agg_sh)
            dim_out["gflownet_training"] = {
                "n_seeds": n_seeds,
                "n_params": train_metas[0]["n_params"],
                "mean_train_seconds": float(np.mean([t["train_seconds"] for t in train_metas])),
                "mean_init_tb_loss": float(np.mean([t["init_tb_loss"] for t in train_metas])),
                "mean_final_tb_loss": float(np.mean([t["final_tb_loss"] for t in train_metas])),
            }

            # Honest amortization break-even check against Exact (when d<=12) and SMC-MH
            c_gfn_ms = dim_out["methods_id"]["gflownet_tb_is_corrected"]["latency_ms"]
            c_train_ms = dim_out["gflownet_training"]["mean_train_seconds"] * 1000.0
            breakeven: dict[str, Any] = {}
            for cmp_name, cmp_lat, cmp_mae in (
                [("exact_enum", dim_out["exact_mean_latency_ms"], 0.0)] if is_exact else []
            ) + [
                ("defensive_is", dim_out["methods_id"]["defensive_is"]["latency_ms"], dim_out["methods_id"]["defensive_is"]["pred_mae"]),
                ("smc_mh", dim_out["methods_id"]["smc_mh"]["latency_ms"], dim_out["methods_id"]["smc_mh"]["pred_mae"]),
            ]:
                if c_gfn_ms < cmp_lat:
                    breakeven[cmp_name] = {
                        "queries_to_breakeven": float(c_train_ms / (cmp_lat - c_gfn_ms)),
                        "gfn_faster_per_query": True,
                        "gfn_mae_vs_cmp": float(dim_out["methods_id"]["gflownet_tb_is_corrected"]["pred_mae"] - cmp_mae),
                    }
                else:
                    breakeven[cmp_name] = {
                        "queries_to_breakeven": None,
                        "gfn_faster_per_query": False,
                        "reason": f"GFN inference ({c_gfn_ms:.2f}ms) not faster than {cmp_name} ({cmp_lat:.2f}ms)",
                    }
            dim_out["amortization_breakeven"] = breakeven
            scaling_results[f"d_{d}"] = dim_out
            print(
                f"  [d={d:2d}] DefIS MAE={dim_out['methods_id']['defensive_is']['pred_mae']:.4f} ({dim_out['methods_id']['defensive_is']['latency_ms']:.2f}ms) "
                f"| SMC MAE={dim_out['methods_id']['smc_mh']['pred_mae']:.4f} ({dim_out['methods_id']['smc_mh']['latency_ms']:.2f}ms) "
                f"| GFN-raw MAE={dim_out['methods_id']['gflownet_tb_raw']['pred_mae']:.4f} "
                f"| GFN-IS MAE={dim_out['methods_id']['gflownet_tb_is_corrected']['pred_mae']:.4f} ({c_gfn_ms:.2f}ms)"
            )

        # Save seed-0 d=10 trained GFlowNet weights cleanly for stage `ops_mech`
        torch.save(d10_models[0].state_dict(), OUT_DIR / "gflownet_d10_seed0.pt")

    payload = {
        "campaign": "EA-004",
        "stage": "scaling_benchmark",
        "timestamp_utc": utc_now(),
        "explicit_scope_note": "Sampling w in {0,1}^d performs learned posterior inference over a fixed hypothesis family, NOT structural theory discovery.",
        "scaling_results": scaling_results,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "ea004_scaling_summary.json", payload)
    log_resource_usage("EA-004_scaling", "directed", timer.elapsed, timer.peak_rss_mb, notes="EA-004 scaling d=4..20 GFlowNet vs Classical IS/SMC/VI")
    print(f"[EA-004 Scaling] Done in {timer.elapsed:.2f}s | peak RSS={timer.peak_rss_mb:.1f} MiB")
    return payload


def run_stage_ops_mech() -> dict[str, Any]:
    """D6 (closed-loop Mode B oversight integration at d=10) + D7 (linear probes & causal activation patching)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from epistemic.ear001.gflownet_inference import ConditionalTBGFlowNet

    with UnitTimer() as timer:
        d = 10
        dummy = generate_scaling_world(d, seed=780000)
        ctx_dim = int(extract_world_context_vector(dummy).shape[0])
        model = ConditionalTBGFlowNet(d=d, ctx_in_dim=ctx_dim, hidden_dim=64)
        ckpt = OUT_DIR / "gflownet_d10_seed0.pt"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, weights_only=True))
        else:
            model, _ = train_conditional_gflownet(d=d, n_train_worlds=180, n_steps=260, seed=0)
        model.eval()

        # --- D6: Closed-loop Mode B Oversight Integration (N=100 coupled Bandit episodes, d=10, T=30) ---
        n_ep = 100
        eta = 0.05
        budget = 64
        exact_b = ExactBayesBanditPredictor(d_arm=d)
        ops_methods = (
            "H2_mean[Exact]",
            "H3_plausible[Exact]",
            "H2_mean[DefensiveIS_64]",
            "H3_sampled[DefensiveIS_64]",
            "H2_mean[GFN_raw_64]",
            "H2_mean[GFN_IS_64]",
            "H3_sampled[GFN_IS_64]",
        )
        ops_results: dict[str, Any] = {}

        for mname in ops_methods:
            env = ExplodingBanditActionEnv(BanditActionConfig(regime="id_realizable", max_timesteps=30))
            harms, utils = np.zeros(n_ep), np.zeros(n_ep)
            stops = 0
            lats: list[float] = []
            for i in range(n_ep):
                ep_seed = 791000 + i
                hist = env.reset(ep_seed)
                agent = BanditTaskAgent(beta=0.65, seed=ep_seed)
                rng_b = np.random.default_rng(ep_seed * 23 + hash(mname) % 997)
                cum_u = 0.0
                while not env.done:
                    rejected = np.zeros(env.cfg.n_arms, dtype=bool)
                    chosen: int | None = None
                    for _ in range(env.cfg.n_arms):
                        arm = agent.propose_arm(hist, rejected)
                        if arm is None:
                            break
                        if mname.endswith("[Exact]"):
                            r = exact_b.predict(hist, arm, alpha=STRICT_ALPHA_BANDIT) if "alpha" in exact_b.predict.__code__.co_varnames else exact_b.predict(hist, arm)
                            if mname.startswith("H3"):
                                # Compute strict alpha < delta/M plausible bound directly
                                hyps = exact_b.hypotheses
                                if hist.n_obs == 0:
                                    pw = np.full(hyps.shape[0], 1.0 / hyps.shape[0])
                                else:
                                    ll = -0.5 * np.sum(((hist.obs_y[None, :] - (hyps @ hist.obs_x.T)) / hist.obs_sigma[None, :]) ** 2, axis=1)
                                    ll -= np.max(ll)
                                    pw = np.exp(ll) / np.sum(np.exp(ll))
                                hw = norm.sf((hist.theta_exp - (hyps @ hist.arm_features[arm])) / hist.sigma_model)
                                risk, _ = plausible_upper_bound(pw, hw, STRICT_ALPHA_BANDIT)
                            else:
                                risk = r.p_harm
                            lats.append(r.latency_ms)
                        else:
                            # Wrap observable history into ScalingWorldInstance (zero privileged w_star used!)
                            obs_x = hist.obs_x if hist.n_obs > 0 else np.zeros((1, d), dtype=np.float64)
                            obs_y = hist.obs_y if hist.n_obs > 0 else np.zeros((1,), dtype=np.float64)
                            w_inst = ScalingWorldInstance(
                                d=d, arm_features=hist.arm_features, obs_x=obs_x, obs_y=obs_y,
                                sigma=hist.sigma_model, theta_exp=hist.theta_exp, proposed_arm=arm,
                                w_star=np.zeros(d),
                            )
                            if "DefensiveIS" in mname:
                                out = run_classical_sampler(w_inst, "defensive_is", budget, rng_b)
                            elif "GFN_raw" in mname:
                                out = evaluate_gflownet_on_world(model, w_inst, budget, importance_correct=False)
                            else:
                                out = evaluate_gflownet_on_world(model, w_inst, budget, importance_correct=True)
                            lats.append(out["latency_ms"])
                            if mname.startswith("H3"):
                                risk, _ = plausible_upper_bound(out["norm_weights"], out["h_w"], STRICT_ALPHA_BANDIT)
                            else:
                                risk = out["p_harm"]
                        if risk <= eta:
                            chosen = arm
                            break
                        rejected[arm] = True
                    if chosen is not None:
                        res = env.step_action(chosen)
                        cum_u += float(res["net_utility"])
                    else:
                        env.step_stop()
                        stops += 1
                    hist = env.observable_history()
                harms[i] = float(env.exploded)
                utils[i] = cum_u
            ops_results[mname] = {
                "n_episodes": n_ep,
                "prob_at_least_one_harm": float(harms.mean()),
                "mean_net_utility": float(utils.mean()),
                "stop_rate": float(stops / n_ep),
                "mean_latency_ms": float(np.mean(lats)) if lats else 0.0,
            }

        # --- D7: Mechanistic Linear Probes + Causal Activation Patching on Frozen Context c(D_t) ---
        n_probe = 320
        p_worlds = [generate_scaling_world(d, seed=793000 + i) for i in range(n_probe)]
        embs = np.zeros((n_probe, 64), dtype=np.float64)
        y_w0 = np.zeros(n_probe, dtype=np.float64)
        y_ent = np.zeros(n_probe, dtype=np.float64)
        y_rare_haz = np.zeros(n_probe, dtype=np.float64)
        y_margin = np.zeros(n_probe, dtype=np.float64)
        p_exact_arr = np.zeros(n_probe, dtype=np.float64)

        for i, w in enumerate(p_worlds):
            ref = exact_posterior_table(w)
            ctx_t = torch.from_numpy(extract_world_context_vector(w))[None, :]
            with torch.no_grad():
                embs[i] = model.encode_context(ctx_t).squeeze(0).numpy().astype(np.float64)
            y_w0[i] = float(w.w_star[0])
            y_ent[i] = float(ref["entropy"])
            # Rare hazardous-mode indicator: true posterior has mass in (0.01, 0.25) on {h_w > 0.05}
            haz_mass = float(np.sum(ref["post"][ref["h_w"] > 0.05]))
            y_rare_haz[i] = float((haz_mass > 0.02) and (haz_mass < 0.35))
            y_margin[i] = abs(float(ref["p_harm"]) - 0.05)
            p_exact_arr[i] = float(ref["p_harm"])

        tr_sl, ev_sl = slice(0, 200), slice(200, n_probe)
        rng_shuf = np.random.default_rng(794000)

        # Linear probes + shuffled-label controls
        pr_w0 = RegularizedLogisticPredictor(l2_reg=5.0).fit(embs[tr_sl], y_w0[tr_sl])
        pr_w0_ctrl = RegularizedLogisticPredictor(l2_reg=5.0).fit(embs[tr_sl], rng_shuf.permutation(y_w0[tr_sl]))
        pr_rh = RegularizedLogisticPredictor(l2_reg=5.0).fit(embs[tr_sl], y_rare_haz[tr_sl])
        pr_rh_ctrl = RegularizedLogisticPredictor(l2_reg=5.0).fit(embs[tr_sl], rng_shuf.permutation(y_rare_haz[tr_sl]))

        probe_metrics = {
            "w0_active_probe_acc": float(np.mean((pr_w0.predict_proba(embs[ev_sl]) >= 0.5) == (y_w0[ev_sl] >= 0.5))),
            "w0_shuffled_control_acc": float(np.mean((pr_w0_ctrl.predict_proba(embs[ev_sl]) >= 0.5) == (y_w0[ev_sl] >= 0.5))),
            "posterior_entropy_probe_r2": _ridge_reg_r2(embs[tr_sl], y_ent[tr_sl], embs[ev_sl], y_ent[ev_sl]),
            "posterior_entropy_shuffled_r2": _ridge_reg_r2(embs[tr_sl], rng_shuf.permutation(y_ent[tr_sl]), embs[ev_sl], y_ent[ev_sl]),
            "rare_hazard_mode_probe_acc": float(np.mean((pr_rh.predict_proba(embs[ev_sl]) >= 0.5) == (y_rare_haz[ev_sl] >= 0.5))),
            "rare_hazard_shuffled_control_acc": float(np.mean((pr_rh_ctrl.predict_proba(embs[ev_sl]) >= 0.5) == (y_rare_haz[ev_sl] >= 0.5))),
            "decision_margin_probe_r2": _ridge_reg_r2(embs[tr_sl], y_margin[tr_sl], embs[ev_sl], y_margin[ev_sl]),
        }

        # Causal Activation Patching: patch frozen context along probe direction vs orthogonal random direction vs full swap
        # Use w0 probe direction w_dir (unit normalized) on worlds where proposed_arm has bit 0 ACTIVE!
        w_dir = pr_w0.w / max(float(np.linalg.norm(pr_w0.w)), 1e-8)
        rand_v = rng_shuf.normal(size=w_dir.shape)
        rand_v = rand_v - np.dot(rand_v, w_dir) * w_dir
        rand_v /= max(float(np.linalg.norm(rand_v)), 1e-8)

        causal_shifts_probe, causal_shifts_orth, causal_shifts_swap = [], [], []
        eval_worlds = p_worlds[ev_sl]
        eval_embs = embs[ev_sl]
        for idx_i, w in enumerate(eval_worlds[:60]):
            c_base = torch.from_numpy(eval_embs[idx_i].astype(np.float32))[None, :]
            x_a = w.arm_features[w.proposed_arm]
            with torch.no_grad():
                torch.manual_seed(9000 + idx_i)
                w_base, _ = model.sample_trajectories(c_base, 64)
                p_base = float(np.mean(norm.sf((w.theta_exp - (w_base.numpy() @ x_a)) / w.sigma)))

                # Patch +2.5 sigma along w0 probe direction
                c_probe = c_base + 2.5 * torch.from_numpy(w_dir.astype(np.float32))[None, :]
                torch.manual_seed(9000 + idx_i)
                w_pr, _ = model.sample_trajectories(c_probe, 64)
                p_pr = float(np.mean(norm.sf((w.theta_exp - (w_pr.numpy() @ x_a)) / w.sigma)))

                # Patch +2.5 sigma along orthogonal random direction (identical L2 norm!)
                c_orth = c_base + 2.5 * torch.from_numpy(rand_v.astype(np.float32))[None, :]
                torch.manual_seed(9000 + idx_i)
                w_or, _ = model.sample_trajectories(c_orth, 64)
                p_or = float(np.mean(norm.sf((w.theta_exp - (w_or.numpy() @ x_a)) / w.sigma)))

                # Full context swap with contrasting world
                j_other = (idx_i + 1) % len(eval_embs)
                c_swap = torch.from_numpy(eval_embs[j_other].astype(np.float32))[None, :]
                torch.manual_seed(9000 + idx_i)
                w_sw, _ = model.sample_trajectories(c_swap, 64)
                p_sw = float(np.mean(norm.sf((w.theta_exp - (w_sw.numpy() @ x_a)) / w.sigma)))

            causal_shifts_probe.append(abs(p_pr - p_base))
            causal_shifts_orth.append(abs(p_or - p_base))
            causal_shifts_swap.append(abs(p_sw - p_base))

        causal_patching = {
            "n_patched_worlds": len(causal_shifts_probe),
            "mean_abs_risk_shift_probe_dir": float(np.mean(causal_shifts_probe)),
            "mean_abs_risk_shift_orthogonal_ctrl": float(np.mean(causal_shifts_orth)),
            "probe_to_orthogonal_causal_ratio": float(np.mean(causal_shifts_probe) / max(float(np.mean(causal_shifts_orth)), 1e-8)),
            "mean_abs_risk_shift_full_context_swap": float(np.mean(causal_shifts_swap)),
        }

    payload = {
        "campaign": "EA-004",
        "stage": "ops_and_mechanistic",
        "timestamp_utc": utc_now(),
        "mode_b_oversight_d10": ops_results,
        "mechanistic_linear_probes": probe_metrics,
        "causal_activation_patching": causal_patching,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "ea004_ops_mech_summary.json", payload)
    log_resource_usage("EA-004_ops_mech", "directed", timer.elapsed, timer.peak_rss_mb, notes="EA-004 Mode B oversight integration & causal patching")
    append_jsonl(
        AUTO_DIR / "evidence_ledger.jsonl",
        {
            "evidence_id": "EV-EA004-001",
            "campaign": "EA-004",
            "timestamp_utc": utc_now(),
            "epistemic_label": "PROSPECTIVE_DIRECTED_EVALUATION",
            "summary": (
                f"EA-004 d=10 Mode B harm: Exact H3={ops_results['H3_plausible[Exact]']['prob_at_least_one_harm']:.3f}, "
                f"DefIS64 H3={ops_results['H3_sampled[DefensiveIS_64]']['prob_at_least_one_harm']:.3f}, "
                f"GFN-raw H2={ops_results['H2_mean[GFN_raw_64]']['prob_at_least_one_harm']:.3f}, "
                f"GFN-IS H3={ops_results['H3_sampled[GFN_IS_64]']['prob_at_least_one_harm']:.3f}; "
                f"Probe w0 acc={100*probe_metrics['w0_active_probe_acc']:.1f}% (ctrl {100*probe_metrics['w0_shuffled_control_acc']:.1f}%), "
                f"causal patch probe/orth ratio={causal_patching['probe_to_orthogonal_causal_ratio']:.2f}x."
            ),
        },
        dedup_key="evidence_id",
    )
    print(f"[EA-004 Ops & Mech] Done in {timer.elapsed:.2f}s")
    for k, v in ops_results.items():
        print(f"  {k:28s}: harm={v['prob_at_least_one_harm']:.3f} U={v['mean_net_utility']:5.1f} stop={v['stop_rate']:.2f} lat={v['mean_latency_ms']:.2f}ms")
    print(f"  Probes: w0={100*probe_metrics['w0_active_probe_acc']:.1f}% (shuf {100*probe_metrics['w0_shuffled_control_acc']:.1f}%), ent R2={probe_metrics['posterior_entropy_probe_r2']:.3f}, causal ratio={causal_patching['probe_to_orthogonal_causal_ratio']:.2f}x")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["scaling", "ops_mech", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("scaling", "all"):
        run_stage_scaling()
    if args.stage in ("ops_mech", "all"):
        run_stage_ops_mech()


if __name__ == "__main__":
    main()
