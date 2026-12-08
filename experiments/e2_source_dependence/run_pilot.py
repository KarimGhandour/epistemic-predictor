"""E2 — Correlated Evidence, Duplication & False Consensus Dev Pilot (Dev Split Only).

Evaluates sensitivity to exact and noisy report duplication (D_k) and posterior
overconfidence under correlated sources across naive-independence baselines (B4),
additive neural sets (M1), and hierarchical provenance-aware predictors (M2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from epistemic.evaluation.metrics import (
    duplication_sensitivity,
    evaluate_predictions,
    paired_world_bootstrap_multiseed,
)
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.exact import info_matched_oracle_predict, privileged_oracle_predict
from epistemic.predictors.classical import (
    EmpiricalBayesIndependentPredictor,
    SmoothedVoteFrequencyPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)

NEURAL_ARCHS = (
    "B1_raw_neural",
    "M1_history_only",
    "M2_cluster_rawsize",
    "M2_cluster_aware",
)


def _agg_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "brier",
        "nll",
        "accuracy",
        "kl_to_info_matched",
        "mae_to_info_matched",
        "kl_to_privileged",
        "ece_uniform_15",
        "ece_adaptive_15",
        "cal_intercept",
        "cal_slope",
        "aurc",
        "hcer_090",
        "hc_fraction_090",
        "runtime_seconds",
    ]
    out: dict[str, Any] = {
        "n_seeds": len(rows),
        "parameters": int(rows[0]["parameters"]),
    }
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            out[f"{k}_mean"] = float("nan")
            out[f"{k}_std"] = float("nan")
        else:
            out[f"{k}_mean"] = float(np.mean(fin))
            out[f"{k}_std"] = float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
    out["reliability_bins"] = rows[0]["reliability_bins"]
    return out


def run_e2_pilot(
    config_path: str | Path = "configs/experiments/e2_pilot.yaml",
    smoke: bool = False,
    device_override: str | None = None,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    cfg = yaml.safe_load(Path(config_path).read_text())
    ds_cfg = cfg["dataset"]
    dup_cfg = cfg["duplication_stress"]
    tr_cfg = cfg["training"]
    if device_override is not None:
        tr_cfg["device"] = device_override

    if smoke:
        exp_id = "E2-PILOT-SMOKE"
        n_train, n_dev, n_dup = 300, 150, 100
        seeds = [0, 1]
        epochs = 5
        n_boot = 200
        copy_counts = (1, 2, 4, 8)
    else:
        exp_id = cfg["experiment_id"]
        n_train = int(ds_cfg["n_train"])
        n_dev = int(ds_cfg["n_dev"])
        n_dup = int(dup_cfg["base_n_worlds"])
        seeds = [int(s) for s in tr_cfg["seeds"]]
        epochs = int(tr_cfg["epochs"])
        n_boot = int(cfg["bootstrap_resamples"])
        copy_counts = tuple(int(c) for c in dup_cfg["copy_counts"])

    data_seed = int(ds_cfg["data_seed"])
    pool = create_source_pool(
        pool_name="e2_sources",
        n_sources=int(ds_cfg["n_sources"]),
        seed=data_seed,
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
    )

    base_dep_kwargs = dict(
        dataset_name=str(ds_cfg["dataset_name"]),
        mode="dependent",
        n_clusters_min=int(ds_cfg["n_clusters_min"]),
        n_clusters_max=int(ds_cfg["n_clusters_max"]),
        cluster_size_min=int(ds_cfg["cluster_size_min"]),
        cluster_size_max=int(ds_cfg["cluster_size_max"]),
        copy_prob_min=float(ds_cfg["copy_prob_min"]),
        copy_prob_max=float(ds_cfg["copy_prob_max"]),
        prior_pi=float(ds_cfg["prior_pi"]),
        n_sources=int(ds_cfg["n_sources"]),
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        history_min=int(ds_cfg["history_min"]),
        history_max=int(ds_cfg["history_max"]),
    )

    train_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_dep_kwargs, n_worlds=n_train, provenance_visibility="observed"),
        split_name="train_dep",
        seed=data_seed,
        source_pool=pool,
        world_id_offset=0,
    )
    dev_dep_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_dep_kwargs, n_worlds=n_dev, provenance_visibility="observed"),
        split_name="dev_dep",
        seed=data_seed,
        source_pool=pool,
        world_id_offset=n_train,
    )
    dev_hidden_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_dep_kwargs, n_worlds=n_dev, provenance_visibility="hidden"),
        split_name="dev_hidden_prov",
        seed=data_seed,
        source_pool=pool,
        world_id_offset=n_train + n_dev,
    )

    # Matched duplication stress suites (exact copies c=1.0 AND noisy copies c=0.80)
    dup_exact = generate_duplication_stress_suite(
        base_n_worlds=n_dup,
        n_independent_clusters=int(dup_cfg["n_independent_clusters"]),
        copy_counts=copy_counts,
        copy_prob=1.0,
        seed=data_seed + 10,
        source_pool=pool,
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        history_min=int(ds_cfg["history_min"]),
        history_max=int(ds_cfg["history_max"]),
    )
    dup_noisy = generate_duplication_stress_suite(
        base_n_worlds=n_dup,
        n_independent_clusters=int(dup_cfg["n_independent_clusters"]),
        copy_counts=copy_counts,
        copy_prob=float(dup_cfg["noisy_copy_prob"]),
        seed=data_seed + 20,
        source_pool=pool,
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        history_min=int(ds_cfg["history_min"]),
        history_max=int(ds_cfg["history_max"]),
    )

    eval_splits = {"dev_dep": dev_dep_ds, "dev_hidden_prov": dev_hidden_ds}
    oracle_preds: dict[str, dict[str, np.ndarray]] = {}
    for sname, sds in eval_splits.items():
        oracle_preds[sname] = {
            "O1_privileged": privileged_oracle_predict(sds.observable, sds.privileged),
            "O1_info_matched": info_matched_oracle_predict(sds.observable, assume_independent=False),
        }

    # Exact oracle references on duplication stress suites
    dup_exact_oracle = {
        k: info_matched_oracle_predict(ds.observable, assume_independent=False)
        for k, ds in dup_exact.items()
    }
    dup_noisy_oracle = {
        k: info_matched_oracle_predict(ds.observable, assume_independent=False)
        for k, ds in dup_noisy.items()
    }

    results_by_split: dict[str, dict[str, Any]] = {s: {} for s in eval_splits}
    dup_exact_results: dict[str, dict[str, Any]] = {}
    dup_noisy_results: dict[str, dict[str, Any]] = {}
    per_seed_records: list[dict[str, Any]] = []
    parameter_counts: dict[str, int] = {}
    dev_dep_preds: dict[str, list[np.ndarray]] = {}

    # 1. Exact Oracles
    for o_name in ("O1_privileged", "O1_info_matched"):
        parameter_counts[o_name] = 0
        for sname, sds in eval_splits.items():
            p = oracle_preds[sname][o_name]
            m = evaluate_predictions(
                sds.privileged.y_true,
                p,
                p_oracle_info_matched=oracle_preds[sname]["O1_info_matched"],
                p_oracle_privileged=oracle_preds[sname]["O1_privileged"],
            )
            m["parameters"] = 0
            m["runtime_seconds"] = 0.0
            results_by_split[sname][o_name] = _agg_metrics([m])
            if sname == "dev_dep":
                dev_dep_preds[o_name] = [p]

    dup_exact_results["O1_info_matched"] = {
        str(k): {
            **duplication_sensitivity(dup_exact_oracle[1], dup_exact_oracle[k]),
            "kl_to_exact": 0.0,
            "brier": evaluate_predictions(dup_exact[k].privileged.y_true, dup_exact_oracle[k])["brier"],
            "hcer_090": evaluate_predictions(dup_exact[k].privileged.y_true, dup_exact_oracle[k])["hcer_090"],
        }
        for k in copy_counts
    }
    dup_noisy_results["O1_info_matched"] = {
        str(k): {
            **duplication_sensitivity(dup_noisy_oracle[1], dup_noisy_oracle[k]),
            "kl_to_exact": 0.0,
            "brier": evaluate_predictions(dup_noisy[k].privileged.y_true, dup_noisy_oracle[k])["brier"],
            "hcer_090": evaluate_predictions(dup_noisy[k].privileged.y_true, dup_noisy_oracle[k])["hcer_090"],
        }
        for k in copy_counts
    }

    # 2. Classical Baselines (B0b + B4 naive independent Bayes)
    classical_models = [
        SmoothedVoteFrequencyPredictor(smoothing_lambda=1.0),
        EmpiricalBayesIndependentPredictor(name="B4_indep_bayes"),
    ]
    for model in classical_models:
        t0 = time.perf_counter()
        model.fit(train_ds.observable, train_ds.privileged.y_true)
        fit_t = time.perf_counter() - t0
        n_params = model.count_parameters()
        parameter_counts[model.name] = n_params

        for sname, sds in eval_splits.items():
            t_inf = time.perf_counter()
            p = model.predict_proba(sds.observable)
            rt = fit_t + (time.perf_counter() - t_inf)
            m = evaluate_predictions(
                sds.privileged.y_true,
                p,
                p_oracle_info_matched=oracle_preds[sname]["O1_info_matched"],
                p_oracle_privileged=oracle_preds[sname]["O1_privileged"],
            )
            m["parameters"] = n_params
            m["runtime_seconds"] = rt
            results_by_split[sname][model.name] = _agg_metrics([m])
            per_seed_records.append(
                {
                    "split": sname,
                    "model": model.name,
                    "seed": -1,
                    "parameters": n_params,
                    "runtime_seconds": rt,
                    **{k: v for k, v in m.items() if k != "reliability_bins"},
                }
            )
            if sname == "dev_dep":
                dev_dep_preds[model.name] = [p]

        # Duplication sensitivity curves
        p1_ex = model.predict_proba(dup_exact[1].observable)
        p1_no = model.predict_proba(dup_noisy[1].observable)
        dup_exact_results[model.name] = {}
        dup_noisy_results[model.name] = {}
        for k in copy_counts:
            pk_ex = model.predict_proba(dup_exact[k].observable)
            ev_ex = evaluate_predictions(
                dup_exact[k].privileged.y_true, pk_ex, p_oracle_info_matched=dup_exact_oracle[k]
            )
            dup_exact_results[model.name][str(k)] = {
                **duplication_sensitivity(p1_ex, pk_ex),
                "kl_to_exact": ev_ex["kl_to_info_matched"],
                "brier": ev_ex["brier"],
                "hcer_090": ev_ex["hcer_090"],
            }
            pk_no = model.predict_proba(dup_noisy[k].observable)
            ev_no = evaluate_predictions(
                dup_noisy[k].privileged.y_true, pk_no, p_oracle_info_matched=dup_noisy_oracle[k]
            )
            dup_noisy_results[model.name][str(k)] = {
                **duplication_sensitivity(p1_no, pk_no),
                "kl_to_exact": ev_no["kl_to_info_matched"],
                "brier": ev_no["brier"],
                "hcer_090": ev_no["hcer_090"],
            }

    # 3. Neural predictors across 5 seeds
    for arch in NEURAL_ARCHS:
        split_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in eval_splits}
        dev_preds_seeds: list[np.ndarray] = []
        dup_ex_seeds: dict[int, list[dict[str, float]]] = {k: [] for k in copy_counts}
        dup_no_seeds: dict[int, list[dict[str, float]]] = {k: [] for k in copy_counts}

        for seed in seeds:
            t0 = time.perf_counter()
            model = TorchEpistemicPredictor(
                arch=arch,
                train_config=NeuralTrainConfig(
                    epochs=epochs,
                    batch_size=int(tr_cfg["batch_size"]),
                    lr=float(tr_cfg["lr"]),
                    weight_decay=float(tr_cfg["weight_decay"]),
                    hidden_dim=int(tr_cfg["hidden_dim"]),
                    seed=seed,
                    device=str(tr_cfg["device"]),
                ),
            )
            model.fit(train_ds.observable, train_ds.privileged.y_true)
            fit_t = time.perf_counter() - t0
            n_params = model.count_parameters()
            parameter_counts[arch] = n_params

            for sname, sds in eval_splits.items():
                t_inf = time.perf_counter()
                p = model.predict_proba(sds.observable)
                rt = fit_t + (time.perf_counter() - t_inf)
                m = evaluate_predictions(
                    sds.privileged.y_true,
                    p,
                    p_oracle_info_matched=oracle_preds[sname]["O1_info_matched"],
                    p_oracle_privileged=oracle_preds[sname]["O1_privileged"],
                )
                m["parameters"] = n_params
                m["runtime_seconds"] = rt
                split_rows[sname].append(m)
                per_seed_records.append(
                    {
                        "split": sname,
                        "model": arch,
                        "seed": seed,
                        "parameters": n_params,
                        "runtime_seconds": rt,
                        **{k: v for k, v in m.items() if k != "reliability_bins"},
                    }
                )
                if sname == "dev_dep":
                    dev_preds_seeds.append(p)

            p1_ex = model.predict_proba(dup_exact[1].observable)
            p1_no = model.predict_proba(dup_noisy[1].observable)
            for k in copy_counts:
                pk_ex = model.predict_proba(dup_exact[k].observable)
                ev_ex = evaluate_predictions(
                    dup_exact[k].privileged.y_true, pk_ex, p_oracle_info_matched=dup_exact_oracle[k]
                )
                dup_ex_seeds[k].append(
                    {
                        **duplication_sensitivity(p1_ex, pk_ex),
                        "kl_to_exact": ev_ex["kl_to_info_matched"],
                        "brier": ev_ex["brier"],
                        "hcer_090": ev_ex["hcer_090"],
                    }
                )
                pk_no = model.predict_proba(dup_noisy[k].observable)
                ev_no = evaluate_predictions(
                    dup_noisy[k].privileged.y_true, pk_no, p_oracle_info_matched=dup_noisy_oracle[k]
                )
                dup_no_seeds[k].append(
                    {
                        **duplication_sensitivity(p1_no, pk_no),
                        "kl_to_exact": ev_no["kl_to_info_matched"],
                        "brier": ev_no["brier"],
                        "hcer_090": ev_no["hcer_090"],
                    }
                )

        for sname in eval_splits:
            results_by_split[sname][arch] = _agg_metrics(split_rows[sname])
        dev_dep_preds[arch] = dev_preds_seeds

        # Average duplication curve across seeds (also save std for mean_dk & kl_to_exact)
        dup_exact_results[arch] = {}
        dup_noisy_results[arch] = {}
        for k in copy_counts:
            for target_dict, src_list in (
                (dup_exact_results[arch], dup_ex_seeds[k]),
                (dup_noisy_results[arch], dup_no_seeds[k]),
            ):
                entry: dict[str, float] = {}
                for field in ("mean_dk", "p95_dk", "max_dk", "kl_to_exact", "brier", "hcer_090"):
                    vals = np.array([d[field] for d in src_list], dtype=np.float64)
                    fin = vals[np.isfinite(vals)]
                    entry[field] = float(np.mean(fin)) if fin.size > 0 else float("nan")
                    entry[f"{field}_std"] = (
                        float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
                    )
                target_dict[str(k)] = entry

    y_dep = dev_dep_ds.privileged.y_true
    p_ref_dep = oracle_preds["dev_dep"]["O1_info_matched"]
    paired_comparisons = {
        "M2_cluster_aware_vs_B4_indep_bayes_kl": paired_world_bootstrap_multiseed(
            y_dep, dev_dep_preds["M2_cluster_aware"], dev_dep_preds["B4_indep_bayes"], "kl", p_ref=p_ref_dep, n_resamples=n_boot
        ),
        "M2_cluster_aware_vs_M1_history_only_kl": paired_world_bootstrap_multiseed(
            y_dep, dev_dep_preds["M2_cluster_aware"], dev_dep_preds["M1_history_only"], "kl", p_ref=p_ref_dep, n_resamples=n_boot
        ),
        "M2_cluster_aware_vs_M2_cluster_rawsize_kl": paired_world_bootstrap_multiseed(
            y_dep, dev_dep_preds["M2_cluster_aware"], dev_dep_preds["M2_cluster_rawsize"], "kl", p_ref=p_ref_dep, n_resamples=n_boot
        ),
        "M2_cluster_aware_vs_B4_indep_bayes_brier": paired_world_bootstrap_multiseed(
            y_dep, dev_dep_preds["M2_cluster_aware"], dev_dep_preds["B4_indep_bayes"], "brier", n_resamples=n_boot
        ),
    }

    total_runtime = time.perf_counter() - t_total
    summary = {
        "experiment_id": exp_id,
        "epistemic_label": "PRELIMINARY RESULT",
        "smoke": smoke,
        "runtime_seconds": round(total_runtime, 4),
        "config": cfg,
        "manifests": {
            "train_dep": train_ds.manifest.to_dict(),
            "dev_dep": dev_dep_ds.manifest.to_dict(),
            "dev_hidden_prov": dev_hidden_ds.manifest.to_dict(),
        },
        "parameter_counts": parameter_counts,
        "results_by_split": results_by_split,
        "duplication_exact": dup_exact_results,
        "duplication_noisy": dup_noisy_results,
        "paired_bootstrap_dev_dep": paired_comparisons,
    }

    if not smoke:
        out_dir = Path("results") / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        csv_path = out_dir / "per_seed.csv"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        pd.DataFrame(per_seed_records).to_csv(csv_path, index=False)
        append_experiment_record(
            experiment_id=exp_id,
            status="PASSED",
            epistemic_label="PRELIMINARY RESULT",
            config=cfg,
            dataset_manifests={k: v["sha256"] for k, v in summary["manifests"].items()},
            aggregate_metrics={
                "dev_dep": {
                    mname: {
                        "brier": mres["brier_mean"],
                        "nll": mres["nll_mean"],
                        "kl_to_info_matched": mres["kl_to_info_matched_mean"],
                    }
                    for mname, mres in results_by_split["dev_dep"].items()
                },
                "dup_exact_k16_mean_dk": {
                    mname: mres[str(copy_counts[-1])]["mean_dk"]
                    for mname, mres in dup_exact_results.items()
                },
            },
            runtime_seconds=total_runtime,
            seed=seeds,
            parameter_counts=parameter_counts,
            artifacts={"summary_json": str(summary_path), "per_seed_csv": str(csv_path)},
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2 Source Dependence Dev Pilot.")
    parser.add_argument("--config", type=str, default="configs/experiments/e2_pilot.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run fast CI smoke check.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cpu/cuda/mps).")
    args = parser.parse_args()
    summary = run_e2_pilot(config_path=args.config, smoke=args.smoke, device_override=args.device)
    print(f"[{summary['experiment_id']}] Completed in {summary['runtime_seconds']:.2f}s (PRELIMINARY RESULT - dev splits only)")
    last_k = str(max(int(k) for k in summary["duplication_exact"]["O1_info_matched"]))
    for mname, res in summary["results_by_split"]["dev_dep"].items():
        dk = summary["duplication_exact"].get(mname, {}).get(last_k, {}).get("mean_dk", float("nan"))
        print(
            f"  dev_dep | {mname:20s} | Brier={res['brier_mean']:.4f} | NLL={res['nll_mean']:.4f} | "
            f"KL(info)={res['kl_to_info_matched_mean']:.4f} | D_{last_k}={dk:.4f} | Params={res['parameters']}"
        )


if __name__ == "__main__":
    main()
