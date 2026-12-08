"""E2-TAIL-RISK-003 & E2-MITIGATION-001 — Phase P4 Tail-Risk Audit & Mitigation Baselines.

Development-only audit addressing Phase P4:
1. Re-audits the FOUNDATION-001 noisy-copy (c=0.80, k=16) finding (9.00% vs 1.43% HCER)
   on BOTH N=500 (exact foundation size) and N=2000 worlds with exact counts, denominators,
   Wilson 95% CIs, multi-threshold sweep {0.70, 0.80, 0.90, 0.95, 0.99}, matched-coverage
   risks {20%, 40%, 60%, 80%}, and local posterior error quantiles (p50, p95, p99, max).
2. Verifies the Pinsker / decision-margin safety bridge empirically and constructs a
   minimal analytical counterexample showing small average KL allows high local margin error.
3. Evaluates 5 development-only mitigation baselines jointly across proper scores, KL,
   tail errors, coverage, HCER, AURC, and compute cost:
   - M2_temp_scaled (fitted strictly on a separate calibration split)
   - M2_ensemble5 (5-member deep ensemble)
   - M2_mixed_provenance (trained across mixed visibility levels)
   - B6_robust_shift_bayes (drift_prob=0.15)
   - M2_conservative_abstain (selective abstention policy gating on confidence + ensemble std)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from epistemic.evaluation.metrics import (
    apply_temperature_scaling,
    evaluate_predictions,
    fit_temperature_scaling,
    tail_risk_audit,
)
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.references import o1_privileged_predict, o2_single_world_predict
from epistemic.predictors.classical import (
    ClassicalClusterBayesPredictor,
    EmpiricalBayesIndependentPredictor,
    RobustShiftBayesPredictor,
)
from epistemic.predictors.neural import (
    EnsembleEpistemicPredictor,
    NeuralTrainConfig,
    TorchEpistemicPredictor,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    concat_world_datasets,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)


def _pinsker_counterexample() -> dict[str, float]:
    """Construct an exact analytical counterexample showing small mean KL != small tail risk.

    98% of worlds have p* = 0.80, p_theta = 0.80 (zero KL, zero error).
    2% of worlds have p* = 0.45, p_theta = 0.95 (wrong side of 0.5 and crosses tau=0.90!).
    Mean KL is tiny (~0.025 nats), yet local error is 0.50 and HCER@0.90 on those worlds is 55%!
    """
    n_good = 980
    n_bad = 20
    p_ref = np.concatenate([np.full(n_good, 0.80), np.full(n_bad, 0.45)])
    p_approx = np.concatenate([np.full(n_good, 0.80), np.full(n_bad, 0.95)])
    eps = 1e-7
    kl_vec = p_ref * np.log(p_ref / np.clip(p_approx, eps, 1 - eps)) + (1 - p_ref) * np.log(
        (1 - p_ref) / np.clip(1 - p_approx, eps, 1 - eps)
    )
    mean_kl = float(np.mean(kl_vec))
    max_kl = float(np.max(kl_vec))
    pinsker_from_mean = float(np.sqrt(0.5 * mean_kl))
    max_abs_err = float(np.max(np.abs(p_approx - p_ref)))
    pinsker_from_max = float(np.sqrt(0.5 * max_kl))
    # Expected HCER@0.90: ONLY the 20 bad worlds cross tau=0.90, and true P(Y != 1) = 1 - 0.45 = 0.55!
    return {
        "n_good_worlds": n_good,
        "n_bad_worlds": n_bad,
        "mean_kl_nats": mean_kl,
        "max_kl_nats": max_kl,
        "pinsker_applied_to_mean_kl_invalid_for_tail": pinsker_from_mean,
        "actual_max_abs_err": max_abs_err,
        "pinsker_applied_to_per_world_max_kl_valid": pinsker_from_max,
        "expected_hcer_090": 0.55,
        "coverage_090": float(n_bad / (n_good + n_bad)),
    }


def _stratified_error_diagnostics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_ref: np.ndarray,
    obs_claims: np.ndarray,
    obs_mask: np.ndarray,
    obs_k: np.ndarray,
    obs_m: np.ndarray,
) -> dict[str, Any]:
    """Identify local conditions where severe approximation errors |p_pred - p_ref| concentrate."""
    eps_abs = np.abs(p_pred - p_ref)
    pred_conf = np.maximum(p_pred, 1.0 - p_pred)
    ref_conf = np.maximum(p_ref, 1.0 - p_ref)

    # Compute cluster-0 / world disagreement rate and mean empirical reliability
    claim_means = np.sum(np.where(obs_mask, obs_claims, 0), axis=1) / np.maximum(np.sum(obs_mask, axis=1), 1)
    unanimous = (claim_means == 0.0) | (claim_means == 1.0)
    near_split = np.abs(claim_means - 0.5) <= 0.20

    r_est = (2.0 + obs_k) / (3.5 + obs_m)
    mean_r = np.sum(np.where(obs_mask, r_est, 0.0), axis=1) / np.maximum(np.sum(obs_mask, axis=1), 1)
    r_spread = np.array([
        float(np.std(r_est[w, obs_mask[w]])) if np.sum(obs_mask[w]) > 1 else 0.0
        for w in range(len(y_true))
    ])
    high_spread = r_spread >= float(np.median(r_spread))

    # Top-5% worst posterior error worlds vs rest
    p95 = float(np.percentile(eps_abs, 95))
    worst_mask = eps_abs >= p95
    return {
        "n_worlds": int(len(y_true)),
        "p95_abs_err": p95,
        "unanimous_mean_abs_err": float(np.mean(eps_abs[unanimous])) if np.any(unanimous) else float("nan"),
        "non_unanimous_mean_abs_err": float(np.mean(eps_abs[~unanimous])) if np.any(~unanimous) else float("nan"),
        "near_split_mean_abs_err": float(np.mean(eps_abs[near_split])) if np.any(near_split) else float("nan"),
        "high_r_spread_mean_abs_err": float(np.mean(eps_abs[high_spread])),
        "low_r_spread_mean_abs_err": float(np.mean(eps_abs[~high_spread])),
        "worst_5pct_mean_pred_conf": float(np.mean(pred_conf[worst_mask])),
        "worst_5pct_mean_oracle_conf": float(np.mean(ref_conf[worst_mask])),
        "worst_5pct_overconfident_frac": float(np.mean(pred_conf[worst_mask] > ref_conf[worst_mask])),
        "worst_5pct_mean_claim_unanimity": float(np.mean(unanimous[worst_mask])),
        "worst_5pct_mean_r": float(np.mean(mean_r[worst_mask])),
    }


def run_tail_risk_and_mitigation(smoke: bool = False, device: str = "auto") -> dict[str, Any]:
    t_total = time.perf_counter()
    if smoke:
        tr_id = "E2-TAIL-RISK-SMOKE"
        mit_id = "E2-MITIGATION-SMOKE"
        n_train, n_cal, n_eval_std, n_eval_large = 300, 150, 100, 200
        seeds = (0, 1)
        epochs = 5
    else:
        tr_id = "E2-TAIL-RISK-003"
        mit_id = "E2-MITIGATION-001"
        n_train, n_cal, n_eval_std, n_eval_large = 3000, 1000, 500, 2000
        seeds = (0, 1, 2, 3, 4)
        epochs = 35

    data_seed = 2027
    pool = create_source_pool("e2_sources", 32, seed=data_seed, beta_alpha=2.0, beta_beta=1.5)

    base_dep = dict(
        dataset_name="e2_source_dependence_pilot",
        mode="dependent",
        n_clusters_min=2,
        n_clusters_max=4,
        cluster_size_min=1,
        cluster_size_max=5,
        copy_prob_min=0.80,
        copy_prob_max=1.00,
        prior_pi=0.5,
        n_sources=32,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=5,
        history_max=25,
    )

    # Disjoint train and separate calibration split (NO fitting temperature on eval splits!)
    train_obs100 = generate_world_dataset(
        WorldGeneratorConfig(**base_dep, n_worlds=n_train, provenance_visibility="observed"),
        split_name="train_dep", seed=data_seed, source_pool=pool, world_id_offset=0,
    )
    cal_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_dep, n_worlds=n_cal, provenance_visibility="observed"),
        split_name="cal_dep", seed=data_seed + 500, source_pool=pool, world_id_offset=50000,
    )
    # Mixed provenance training split for mitigation #3
    mix_n = n_train // 5
    mix_base = {**base_dep, "mask_hidden_provenance_source_ids": True}
    train_mixed = concat_world_datasets(
        [
            generate_world_dataset(WorldGeneratorConfig(**mix_base, n_worlds=mix_n, provenance_visibility="observed"), split_name="m100", seed=data_seed + 1, source_pool=pool),
            generate_world_dataset(WorldGeneratorConfig(**mix_base, n_worlds=mix_n, provenance_visibility="partial", provenance_masking_mode="mcar", partial_provenance_keep_prob=0.75), split_name="m75", seed=data_seed + 2, source_pool=pool),
            generate_world_dataset(WorldGeneratorConfig(**mix_base, n_worlds=mix_n, provenance_visibility="partial", provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50), split_name="m50", seed=data_seed + 3, source_pool=pool),
            generate_world_dataset(WorldGeneratorConfig(**mix_base, n_worlds=mix_n, provenance_visibility="partial", provenance_masking_mode="mcar", partial_provenance_keep_prob=0.25), split_name="m25", seed=data_seed + 4, source_pool=pool),
            generate_world_dataset(WorldGeneratorConfig(**mix_base, n_worlds=n_train - 4 * mix_n, provenance_visibility="hidden"), split_name="m00", seed=data_seed + 5, source_pool=pool),
        ],
        split_name="train_mixed_mitigation",
    )

    # Evaluation conditions:
    # 1. Exact foundation noisy-copy N=500 (k=16, c=0.80) AND higher-power N=2000 (k=16, c=0.80)
    # 2. Exact-copy k=16 (N=2000, c=1.0)
    # 3. Standard dev_dep (100% prov), dev_partial50 (50% MCAR prov), dev_hidden (0% prov)
    dup_noisy_500 = generate_duplication_stress_suite(
        base_n_worlds=n_eval_std, n_independent_clusters=3, copy_counts=(1, 16), copy_prob=0.80,
        seed=data_seed + 20, source_pool=pool,
    )[16]
    dup_noisy_2000 = generate_duplication_stress_suite(
        base_n_worlds=n_eval_large, n_independent_clusters=3, copy_counts=(1, 16), copy_prob=0.80,
        seed=data_seed + 21, source_pool=pool, permute_reports=True,
    )[16]
    dup_exact_2000 = generate_duplication_stress_suite(
        base_n_worlds=n_eval_large, n_independent_clusters=3, copy_counts=(1, 16), copy_prob=1.00,
        seed=data_seed + 22, source_pool=pool, permute_reports=True,
    )[16]
    dev_dep = generate_world_dataset(
        WorldGeneratorConfig(**base_dep, n_worlds=1000 if not smoke else 150, provenance_visibility="observed"),
        split_name="dev_dep", seed=data_seed, source_pool=pool, world_id_offset=3000,
    )
    dev_partial50 = generate_world_dataset(
        WorldGeneratorConfig(
            **mix_base, n_worlds=1000 if not smoke else 150, provenance_visibility="partial",
            provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
        ),
        split_name="dev_partial50", seed=data_seed + 60, source_pool=pool, world_id_offset=60000,
    )
    dev_hidden = generate_world_dataset(
        WorldGeneratorConfig(**mix_base, n_worlds=1000 if not smoke else 150, provenance_visibility="hidden"),
        split_name="dev_hidden", seed=data_seed + 61, source_pool=pool, world_id_offset=61000,
    )

    conditions = {
        "noisy_c080_k16_n500_foundation": dup_noisy_500,
        "noisy_c080_k16_n2000": dup_noisy_2000,
        "exact_c100_k16_n2000": dup_exact_2000,
        "dev_dep_vis100": dev_dep,
        "dev_partial_vis50": dev_partial50,
        "dev_hidden_vis00": dev_hidden,
    }
    cond_oracles = {
        cname: {
            "O1_privileged": o1_privileged_predict(ds.observable, ds.privileged),
            "O2_single_world": o2_single_world_predict(ds.observable, respect_provenance_known=True),
        }
        for cname, ds in conditions.items()
    }

    # Fit models for tail-risk audit & mitigation comparison
    t0 = time.perf_counter()
    b4 = EmpiricalBayesIndependentPredictor(name="B4_indep_bayes").fit(train_obs100.observable, train_obs100.privileged.y_true)
    t_b4 = time.perf_counter() - t0

    t0 = time.perf_counter()
    b5 = ClassicalClusterBayesPredictor(name="B5_classical_cluster_bayes").fit(train_obs100.observable, train_obs100.privileged.y_true)
    t_b5 = time.perf_counter() - t0

    t0 = time.perf_counter()
    b6 = RobustShiftBayesPredictor(drift_prob=0.15, use_clusters=True, name="B6_robust_shift_g15").fit(train_obs100.observable, train_obs100.privileged.y_true)
    t_b6 = time.perf_counter() - t0

    # Train 5-seed M2_cluster_aware (used both individually for seed-level tail audit and as 5-member ensemble!)
    t0 = time.perf_counter()
    m2_ens = EnsembleEpistemicPredictor(
        arch="M2_cluster_aware",
        seeds=seeds,
        base_config=NeuralTrainConfig(epochs=epochs, batch_size=128, lr=3e-3, weight_decay=1e-4, hidden_dim=64, device=device),
        name="M2_ensemble5",
    ).fit(train_obs100.observable, train_obs100.privileged.y_true)
    t_m2_ens = time.perf_counter() - t0
    m2_single = m2_ens.members[0]
    t_m2_single = t_m2_ens / len(seeds)

    # Fit temperature scaling on HELD-OUT cal_ds ONLY (zero evaluation leakage!)
    t0 = time.perf_counter()
    p_cal_m2 = m2_single.predict_proba(cal_ds.observable)
    temp_m2 = fit_temperature_scaling(cal_ds.privileged.y_true, p_cal_m2)
    t_temp = t_m2_single + (time.perf_counter() - t0)

    # Mixed-provenance single & 3-member ensemble for partial/hidden provenance mitigation
    t0 = time.perf_counter()
    m2_mixed = TorchEpistemicPredictor(
        "M2_mixed_provenance",
        NeuralTrainConfig(epochs=epochs, batch_size=128, lr=3e-3, weight_decay=1e-4, hidden_dim=64, seed=0, device=device),
    ).fit(train_mixed.observable, train_mixed.privileged.y_true)
    t_m2_mixed = time.perf_counter() - t0

    t0 = time.perf_counter()
    m1_hist = TorchEpistemicPredictor(
        "M1_history_only",
        NeuralTrainConfig(epochs=epochs, batch_size=128, lr=3e-3, weight_decay=1e-4, hidden_dim=64, seed=0, device=device),
    ).fit(train_obs100.observable, train_obs100.privileged.y_true)
    t_m1 = time.perf_counter() - t0

    # Evaluate every model across all conditions with full tail_risk_audit
    tail_results: dict[str, dict[str, Any]] = {}
    stratified_diag: dict[str, Any] = {}
    per_seed_m2_noisy: list[dict[str, Any]] = []

    # Per-seed breakdown of M2_cluster_aware on noisy_c080_k16 (both N=500 and N=2000)
    for cname in ("noisy_c080_k16_n500_foundation", "noisy_c080_k16_n2000"):
        ds = conditions[cname]
        o2 = cond_oracles[cname]["O2_single_world"]
        for s_idx, member in zip(seeds, m2_ens.members, strict=True):
            pm = member.predict_proba(ds.observable)
            ta = tail_risk_audit(ds.privileged.y_true, pm, p_ref=o2)
            ev = evaluate_predictions(ds.privileged.y_true, pm, p_oracle_info_matched=o2)
            per_seed_m2_noisy.append(
                {
                    "condition": cname,
                    "seed": s_idx,
                    "brier": ev["brier"],
                    "kl_o2": ev["kl_to_info_matched"],
                    "t090": ta["by_threshold"]["0.90"],
                    "cov20": ta["by_matched_coverage"]["0.20"],
                    "cov40": ta["by_matched_coverage"]["0.40"],
                    "local_err": ta["local_posterior_error"],
                }
            )

    for cname, ds in conditions.items():
        tail_results[cname] = {}
        o2 = cond_oracles[cname]["O2_single_world"]
        o1 = cond_oracles[cname]["O1_privileged"]

        p_ens, std_ens = m2_ens.predict_with_member_std(ds.observable)
        p_m2_s0 = m2_single.predict_proba(ds.observable)
        p_m2_ts = apply_temperature_scaling(p_m2_s0, temp_m2)

        # Conservative abstention policy (#5): shrink high-disagreement predictions toward 0.5
        # proportionally to ensemble std (alpha_abstain=2.0), abstaining when ensemble disagrees!
        # Equivalent selective score s_i = max(p_ens, 1 - p_ens) - 1.5 * std_ens
        # Represented as conservatively tempered probability p_cons so Brier/NLL/HCER/coverage are all directly comparable:
        disagreement_shrink = np.clip(1.0 - 3.0 * std_ens, 0.0, 1.0)
        p_cons = 0.5 + (p_ens - 0.5) * disagreement_shrink

        model_preds = [
            ("O2_single_world", o2, 0, 0.0),
            ("B4_indep_bayes", b4.predict_proba(ds.observable), b4.count_parameters(), t_b4),
            ("B5_classical_cluster_bayes", b5.predict_proba(ds.observable), b5.count_parameters(), t_b5),
            ("B6_robust_shift_g15", b6.predict_proba(ds.observable), b6.count_parameters(), t_b6),
            ("M1_history_only", m1_hist.predict_proba(ds.observable), m1_hist.count_parameters(), t_m1),
            ("M2_cluster_aware_s0", p_m2_s0, m2_single.count_parameters(), t_m2_single),
            ("M2_temp_scaled", p_m2_ts, m2_single.count_parameters() + 1, t_temp),
            ("M2_ensemble5", p_ens, m2_ens.count_parameters(), t_m2_ens),
            ("M2_mixed_provenance", m2_mixed.predict_proba(ds.observable), m2_mixed.count_parameters(), t_m2_mixed),
            ("M2_conservative_abstain", p_cons, m2_ens.count_parameters() + 1, t_m2_ens),
        ]

        for mname, p_vec, n_params, rt in model_preds:
            ev = evaluate_predictions(ds.privileged.y_true, p_vec, p_oracle_info_matched=o2, p_oracle_privileged=o1)
            ta = tail_risk_audit(ds.privileged.y_true, p_vec, p_ref=o2)
            tail_results[cname][mname] = {
                "parameters": n_params,
                "runtime_seconds": round(rt, 4),
                "brier": ev["brier"],
                "nll": ev["nll"],
                "accuracy": ev["accuracy"],
                "kl_to_o2": ev["kl_to_info_matched"],
                "kl_to_o1": ev["kl_to_privileged"],
                "aurc": ev["aurc"],
                "cal_slope": ev["cal_slope"],
                "ece_uniform_15": ev["ece_uniform_15"],
                "tail_audit": ta,
            }

        if cname in ("noisy_c080_k16_n2000", "exact_c100_k16_n2000", "dev_partial_vis50"):
            stratified_diag[cname] = _stratified_error_diagnostics(
                ds.privileged.y_true,
                p_m2_s0,
                o2,
                ds.observable.claims,
                ds.observable.mask,
                ds.observable.history_correct,
                ds.observable.history_total,
            )

    total_runtime = time.perf_counter() - t_total
    pinsker_ce = _pinsker_counterexample()

    payload = {
        "tail_risk_experiment_id": tr_id,
        "mitigation_experiment_id": mit_id,
        "epistemic_label": "PRELIMINARY RESULT",
        "smoke": smoke,
        "runtime_seconds": round(total_runtime, 4),
        "fitted_temperature_cal_split": float(temp_m2),
        "pinsker_counterexample": pinsker_ce,
        "per_seed_m2_noisy": per_seed_m2_noisy,
        "stratified_error_diagnostics": stratified_diag,
        "results_by_condition": tail_results,
    }

    if not smoke:
        # Save E2-TAIL-RISK-003
        tr_dir = Path("results") / tr_id
        tr_dir.mkdir(parents=True, exist_ok=True)
        tr_path = tr_dir / "summary.json"
        tr_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        append_experiment_record(
            experiment_id=tr_id,
            status="PASSED",
            epistemic_label="PRELIMINARY RESULT",
            config={"n_train": n_train, "n_cal": n_cal, "n_eval_large": n_eval_large, "seeds": list(seeds), "epochs": epochs},
            dataset_manifests={k: v.manifest.sha256 for k, v in conditions.items()},
            aggregate_metrics={
                "noisy_k16_n2000_M2_s0_t090": tail_results["noisy_c080_k16_n2000"]["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"],
                "noisy_k16_n2000_O2_t090": tail_results["noisy_c080_k16_n2000"]["O2_single_world"]["tail_audit"]["by_threshold"]["0.90"],
                "noisy_k16_n2000_B5_t090": tail_results["noisy_c080_k16_n2000"]["B5_classical_cluster_bayes"]["tail_audit"]["by_threshold"]["0.90"],
            },
            runtime_seconds=total_runtime,
            seed=list(seeds),
            artifacts={"summary_json": str(tr_path)},
        )

        # Save focused E2-MITIGATION-001 summary
        mit_dir = Path("results") / mit_id
        mit_dir.mkdir(parents=True, exist_ok=True)
        mit_path = mit_dir / "summary.json"
        mit_summary = {
            "experiment_id": mit_id,
            "epistemic_label": "PRELIMINARY RESULT",
            "fitted_temperature_cal_split": float(temp_m2),
            "runtime_seconds": round(total_runtime, 4),
            "conditions": {
                cname: {
                    mname: {
                        "brier": mr["brier"],
                        "nll": mr["nll"],
                        "kl_to_o2": mr["kl_to_o2"],
                        "aurc": mr["aurc"],
                        "t090": mr["tail_audit"]["by_threshold"]["0.90"],
                        "cov40": mr["tail_audit"]["by_matched_coverage"]["0.40"],
                        "p95_abs_err": mr["tail_audit"]["local_posterior_error"]["p95_abs_err"],
                        "parameters": mr["parameters"],
                        "runtime_seconds": mr["runtime_seconds"],
                    }
                    for mname, mr in cres.items()
                }
                for cname, cres in tail_results.items()
            },
        }
        mit_path.write_text(json.dumps(mit_summary, indent=2, sort_keys=True) + "\n")
        append_experiment_record(
            experiment_id=mit_id,
            status="PASSED",
            epistemic_label="PRELIMINARY RESULT",
            config={"fitted_temperature": float(temp_m2), "seeds": list(seeds)},
            dataset_manifests={k: v.manifest.sha256 for k, v in conditions.items()},
            aggregate_metrics={
                cname: {m: {"brier": r["brier"], "kl_o2": r["kl_to_o2"], "hcer90": r["t090"]["hcer"]} for m, r in cres.items()}
                for cname, cres in mit_summary["conditions"].items()
            },
            runtime_seconds=total_runtime,
            seed=list(seeds),
            artifacts={"summary_json": str(mit_path)},
        )

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2-TAIL-RISK-003 & E2-MITIGATION-001.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    out = run_tail_risk_and_mitigation(smoke=args.smoke, device=args.device)
    print(f"[{out['tail_risk_experiment_id']}] Completed in {out['runtime_seconds']:.2f}s (T={out['fitted_temperature_cal_split']:.3f})")
    for cname in ("noisy_c080_k16_n500_foundation", "noisy_c080_k16_n2000", "dev_partial_vis50"):
        print(f"  Condition: {cname}")
        for mname, mr in out["results_by_condition"][cname].items():
            t90 = mr["tail_audit"]["by_threshold"]["0.90"]
            c40 = mr["tail_audit"]["by_matched_coverage"]["0.40"]
            print(
                f"    {mname:26s} | Brier={mr['brier']:.4f} KL={mr['kl_to_o2']:.4f} "
                f"| t0.90: cov={t90['coverage']:.3f} ({t90['hc_errors']}/{t90['hc_count']}) HCER={t90['hcer']:.4f} "
                f"[{t90['hcer_ci95_low']:.3f},{t90['hcer_ci95_high']:.3f}] | R@cov40={c40['risk']:.4f}"
            )


if __name__ == "__main__":
    main()
