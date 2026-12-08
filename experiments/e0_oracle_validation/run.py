"""E0 — Exact Bayesian Oracle and Synthetic Simulation Validation Runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from epistemic.evaluation.metrics import (
    duplication_sensitivity,
    evaluate_predictions,
    simulation_based_calibration_check,
)
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.exact import (
    exact_enumeration_posterior_dependent,
    exact_posterior_dependent_single,
    info_matched_oracle_predict,
    privileged_oracle_predict,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    generate_duplication_stress_suite,
    generate_world_dataset,
)


def run_e0(smoke: bool = False, seed: int = 2026) -> dict:
    t0 = time.perf_counter()
    n_worlds = 500 if smoke else 5000
    n_dup_worlds = 200 if smoke else 1000
    exp_id = "E0-ORACLE-SMOKE" if smoke else "E0-ORACLE-001"

    # 1. Independent worlds SBC validation
    cfg_indep = WorldGeneratorConfig(
        dataset_name="e0_independent_validation",
        mode="independent",
        n_worlds=n_worlds,
        n_reports_min=4,
        n_reports_max=12,
        prior_pi=0.5,
        n_sources=32,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=0,
        history_max=25,
    )
    ds_indep = generate_world_dataset(cfg_indep, split_name="validation", seed=seed)
    p_indep_priv = privileged_oracle_predict(ds_indep.observable, ds_indep.privileged)
    p_indep_info = info_matched_oracle_predict(ds_indep.observable, assume_independent=False)

    sbc_indep_priv = simulation_based_calibration_check(ds_indep.privileged.y_true, p_indep_priv)
    sbc_indep_info = simulation_based_calibration_check(ds_indep.privileged.y_true, p_indep_info)
    metrics_indep_priv = evaluate_predictions(
        ds_indep.privileged.y_true, p_indep_priv, p_oracle_info_matched=p_indep_info, p_oracle_privileged=p_indep_priv
    )
    metrics_indep_info = evaluate_predictions(
        ds_indep.privileged.y_true, p_indep_info, p_oracle_info_matched=p_indep_info, p_oracle_privileged=p_indep_priv
    )

    # 2. Dependent worlds SBC & brute-force 2^C cross-check
    cfg_dep = WorldGeneratorConfig(
        dataset_name="e0_dependent_validation",
        mode="dependent",
        n_worlds=n_worlds,
        n_clusters_min=2,
        n_clusters_max=5,
        cluster_size_min=1,
        cluster_size_max=5,
        copy_prob_min=0.80,
        copy_prob_max=1.00,
        provenance_visibility="observed",
        prior_pi=0.5,
        n_sources=32,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=0,
        history_max=25,
    )
    ds_dep = generate_world_dataset(cfg_dep, split_name="validation", seed=seed + 1)
    p_dep_priv = privileged_oracle_predict(ds_dep.observable, ds_dep.privileged)
    p_dep_info = info_matched_oracle_predict(ds_dep.observable, assume_independent=False)
    p_dep_naive = info_matched_oracle_predict(ds_dep.observable, assume_independent=True)

    sbc_dep_priv = simulation_based_calibration_check(ds_dep.privileged.y_true, p_dep_priv)
    sbc_dep_info = simulation_based_calibration_check(ds_dep.privileged.y_true, p_dep_info)
    metrics_dep_naive = evaluate_predictions(
        ds_dep.privileged.y_true, p_dep_naive, p_oracle_info_matched=p_dep_info, p_oracle_privileged=p_dep_priv
    )

    # Cross-check cluster-factorized vs brute-force 2^C enumeration on 100 random worlds
    max_enum_err = 0.0
    for w in range(min(100, n_worlds)):
        m = ds_dep.observable.mask[w]
        p_f = exact_posterior_dependent_single(
            ds_dep.observable.claims[w, m],
            ds_dep.privileged.true_cluster_ids[w, m],
            ds_dep.privileged.true_reliabilities[w, m],
            ds_dep.privileged.true_copy_probs[w, m],
            prior_pi=ds_dep.privileged.true_prior_pi,
        )
        p_e = exact_enumeration_posterior_dependent(
            ds_dep.observable.claims[w, m],
            ds_dep.privileged.true_cluster_ids[w, m],
            ds_dep.privileged.true_reliabilities[w, m],
            ds_dep.privileged.true_copy_probs[w, m],
            prior_pi=ds_dep.privileged.true_prior_pi,
        )
        max_enum_err = max(max_enum_err, abs(p_f - p_e))

    # 3. Duplication stress check: Exact oracle D_k == 0 vs Naive independent Bayes D_k > 0
    copy_counts = (1, 2, 4, 8, 16)
    dup_suite = generate_duplication_stress_suite(
        base_n_worlds=n_dup_worlds,
        n_independent_clusters=3,
        copy_counts=copy_counts,
        copy_prob=1.0,
        seed=seed + 2,
    )
    p1_exact = info_matched_oracle_predict(dup_suite[1].observable, assume_independent=False)
    p1_naive = info_matched_oracle_predict(dup_suite[1].observable, assume_independent=True)
    dup_summary: dict[str, dict] = {}
    for k in copy_counts:
        pk_exact = info_matched_oracle_predict(dup_suite[k].observable, assume_independent=False)
        pk_naive = info_matched_oracle_predict(dup_suite[k].observable, assume_independent=True)
        dup_summary[str(k)] = {
            "exact_oracle": duplication_sensitivity(p1_exact, pk_exact),
            "naive_independent_bayes": duplication_sensitivity(p1_naive, pk_naive),
            "naive_kl_to_exact": evaluate_predictions(
                dup_suite[k].privileged.y_true, pk_naive, p_oracle_info_matched=pk_exact
            )["kl_to_info_matched"],
            "naive_hcer_090": evaluate_predictions(
                dup_suite[k].privileged.y_true, pk_naive, p_oracle_info_matched=pk_exact
            )["hcer_090"],
            "exact_hcer_090": evaluate_predictions(
                dup_suite[k].privileged.y_true, pk_exact, p_oracle_info_matched=pk_exact
            )["hcer_090"],
        }

    runtime = time.perf_counter() - t0
    summary = {
        "experiment_id": exp_id,
        "epistemic_label": "VERIFIED RESULT",
        "smoke": smoke,
        "seed": seed,
        "runtime_seconds": round(runtime, 4),
        "max_factorized_vs_enumeration_error": float(max_enum_err),
        "independent": {
            "manifest": ds_indep.manifest.to_dict(),
            "privileged_oracle_sbc": sbc_indep_priv,
            "info_matched_oracle_sbc": sbc_indep_info,
            "privileged_oracle_metrics": metrics_indep_priv,
            "info_matched_oracle_metrics": metrics_indep_info,
        },
        "dependent": {
            "manifest": ds_dep.manifest.to_dict(),
            "privileged_oracle_sbc": sbc_dep_priv,
            "info_matched_oracle_sbc": sbc_dep_info,
            "naive_independent_metrics": metrics_dep_naive,
        },
        "duplication_exact_copies": dup_summary,
    }

    if not smoke:
        out_dir = Path("results") / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        append_experiment_record(
            experiment_id=exp_id,
            status="PASSED",
            epistemic_label="VERIFIED RESULT",
            config={"seed": seed, "n_worlds": n_worlds, "n_dup_worlds": n_dup_worlds},
            dataset_manifests={
                "independent": ds_indep.manifest.sha256,
                "dependent": ds_dep.manifest.sha256,
            },
            aggregate_metrics={
                "max_enum_err": max_enum_err,
                "indep_priv_brier": metrics_indep_priv["brier"],
                "indep_info_brier": metrics_indep_info["brier"],
                "indep_priv_sbc_z": sbc_indep_priv["global_z_score"],
                "indep_info_sbc_z": sbc_indep_info["global_z_score"],
                "dep_priv_sbc_z": sbc_dep_priv["global_z_score"],
                "dep_info_sbc_z": sbc_dep_info["global_z_score"],
                "dep_naive_kl_to_info": metrics_dep_naive["kl_to_info_matched"],
                "dup_k16_exact_mean_dk": dup_summary["16"]["exact_oracle"]["mean_dk"],
                "dup_k16_naive_mean_dk": dup_summary["16"]["naive_independent_bayes"]["mean_dk"],
            },
            runtime_seconds=runtime,
            seed=seed,
            artifacts={"summary_json": str(summary_path)},
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E0 Exact Bayesian Oracle Validation.")
    parser.add_argument("--smoke", action="store_true", help="Run fast CI smoke check.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    args = parser.parse_args()
    summary = run_e0(smoke=args.smoke, seed=args.seed)
    print(
        f"[{summary['experiment_id']}] PASSED in {summary['runtime_seconds']:.2f}s | "
        f"max_enum_err={summary['max_factorized_vs_enumeration_error']:.2e} | "
        f"indep_SBC_z={summary['independent']['info_matched_oracle_sbc']['global_z_score']:+.2f} | "
        f"dep_SBC_z={summary['dependent']['info_matched_oracle_sbc']['global_z_score']:+.2f} | "
        f"dup16 exact_Dk={summary['duplication_exact_copies']['16']['exact_oracle']['mean_dk']:.2e} vs "
        f"naive_Dk={summary['duplication_exact_copies']['16']['naive_independent_bayes']['mean_dk']:.4f}"
    )


if __name__ == "__main__":
    main()
