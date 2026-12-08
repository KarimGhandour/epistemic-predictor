"""E1 — Epistemic Contextualization Preliminary Development Pilot (Dev Split Only).

Strictly evaluates on development splits (dev, dev_unseen, dev_rel_shift) to validate
machinery, check information-matched ablations, and identify confounders without
touching locked confirmatory test splits.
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

from epistemic.evaluation.metrics import evaluate_predictions, paired_world_bootstrap_multiseed
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.exact import info_matched_oracle_predict, privileged_oracle_predict
from epistemic.predictors.classical import (
    DawidSkenePredictor,
    EmpiricalBayesIndependentPredictor,
    MajorityVotePredictor,
    SmoothedVoteFrequencyPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)

NEURAL_ARCHS = (
    "B1_raw_neural",
    "B2_source_id_neural",
    "M1_flat_concat",
    "M1_deepsets",
    "M1_history_only",
)


def _aggregate_seed_metrics(per_seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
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
    agg: dict[str, Any] = {
        "n_seeds": len(per_seed_rows),
        "parameters": int(per_seed_rows[0]["parameters"]),
    }
    for k in keys:
        vals = np.array([r[k] for r in per_seed_rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            agg[f"{k}_mean"] = float("nan")
            agg[f"{k}_std"] = float("nan")
        else:
            agg[f"{k}_mean"] = float(np.mean(finite))
            agg[f"{k}_std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    # Keep first seed's reliability bins for diagnostic plotting
    agg["reliability_bins"] = per_seed_rows[0]["reliability_bins"]
    return agg


def run_e1_pilot(
    config_path: str | Path = "configs/experiments/e1_pilot.yaml",
    smoke: bool = False,
    device_override: str | None = None,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    cfg = yaml.safe_load(Path(config_path).read_text())

    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    if device_override is not None:
        tr_cfg["device"] = device_override

    if smoke:
        exp_id = "E1-PILOT-SMOKE"
        n_train, n_dev = 300, 150
        seeds = [0, 1]
        epochs = 5
        n_boot = 200
    else:
        exp_id = cfg["experiment_id"]
        n_train = int(ds_cfg["n_train"])
        n_dev = int(ds_cfg["n_dev"])
        seeds = [int(s) for s in tr_cfg["seeds"]]
        epochs = int(tr_cfg["epochs"])
        n_boot = int(cfg["bootstrap_resamples"])

    data_seed = int(ds_cfg["data_seed"])
    pool_seen = create_source_pool(
        pool_name="e1_seen_sources",
        n_sources=int(ds_cfg["n_sources"]),
        seed=data_seed,
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        id_offset=0,
    )
    pool_unseen = create_source_pool(
        pool_name="e1_unseen_sources",
        n_sources=int(ds_cfg["n_sources"]),
        seed=data_seed + 100,
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        id_offset=1000,
    )

    base_kwargs = dict(
        dataset_name=str(ds_cfg["dataset_name"]),
        mode="independent",
        n_reports_min=int(ds_cfg["n_reports_min"]),
        n_reports_max=int(ds_cfg["n_reports_max"]),
        prior_pi=float(ds_cfg["prior_pi"]),
        n_sources=int(ds_cfg["n_sources"]),
        beta_alpha=float(ds_cfg["beta_alpha"]),
        beta_beta=float(ds_cfg["beta_beta"]),
        history_min=int(ds_cfg["history_min"]),
        history_max=int(ds_cfg["history_max"]),
    )

    train_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_train),
        split_name="train",
        seed=data_seed,
        source_pool=pool_seen,
        world_id_offset=0,
    )
    dev_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_dev),
        split_name="dev",
        seed=data_seed,
        source_pool=pool_seen,
        world_id_offset=n_train,
    )
    dev_unseen_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_dev),
        split_name="dev_unseen",
        seed=data_seed,
        source_pool=pool_unseen,
        world_id_offset=n_train + n_dev,
    )
    dev_shift_ds = generate_world_dataset(
        WorldGeneratorConfig(
            **base_kwargs,
            n_worlds=n_dev,
            reliability_shift_delta=float(ds_cfg["reliability_shift_delta"]),
        ),
        split_name="dev_rel_shift",
        seed=data_seed,
        source_pool=pool_seen,
        world_id_offset=n_train + 2 * n_dev,
    )

    eval_splits = {
        "dev": dev_ds,
        "dev_unseen": dev_unseen_ds,
        "dev_rel_shift": dev_shift_ds,
    }

    # Exact oracle references per split
    oracle_preds: dict[str, dict[str, np.ndarray]] = {}
    for sname, sds in eval_splits.items():
        oracle_preds[sname] = {
            "O1_privileged": privileged_oracle_predict(sds.observable, sds.privileged),
            "O1_info_matched": info_matched_oracle_predict(sds.observable, assume_independent=False),
        }

    results_by_split: dict[str, dict[str, Any]] = {s: {} for s in eval_splits}
    per_seed_records: list[dict[str, Any]] = []
    parameter_counts: dict[str, int] = {}
    split_seed_preds: dict[str, dict[str, list[np.ndarray]]] = {
        "dev": {},
        "dev_unseen": {},
    }

    # 1. Record exact oracles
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
            results_by_split[sname][o_name] = _aggregate_seed_metrics([m])
            if sname in split_seed_preds:
                split_seed_preds[sname][o_name] = [p]

    # 2. Fit & evaluate classical baselines
    classical_models = [
        MajorityVotePredictor(),
        SmoothedVoteFrequencyPredictor(smoothing_lambda=1.0),
        DawidSkenePredictor(max_iter=50),
        EmpiricalBayesIndependentPredictor(name="B3_EB_indep_bayes"),
    ]
    for model in classical_models:
        t0 = time.perf_counter()
        model.fit(train_ds.observable, train_ds.privileged.y_true)
        fit_time = time.perf_counter() - t0
        n_params = model.count_parameters()
        parameter_counts[model.name] = n_params

        for sname, sds in eval_splits.items():
            t_inf = time.perf_counter()
            p = model.predict_proba(sds.observable)
            rt = fit_time + (time.perf_counter() - t_inf)
            m = evaluate_predictions(
                sds.privileged.y_true,
                p,
                p_oracle_info_matched=oracle_preds[sname]["O1_info_matched"],
                p_oracle_privileged=oracle_preds[sname]["O1_privileged"],
            )
            m["parameters"] = n_params
            m["runtime_seconds"] = rt
            results_by_split[sname][model.name] = _aggregate_seed_metrics([m])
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
            if sname in split_seed_preds:
                split_seed_preds[sname][model.name] = [p]

    # 3. Fit & evaluate neural predictors across seeds
    for arch in NEURAL_ARCHS:
        split_seed_metrics: dict[str, list[dict[str, Any]]] = {s: [] for s in eval_splits}
        for sname in split_seed_preds:
            split_seed_preds[sname][arch] = []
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
            fit_time = time.perf_counter() - t0
            n_params = model.count_parameters()
            parameter_counts[arch] = n_params

            for sname, sds in eval_splits.items():
                t_inf = time.perf_counter()
                p = model.predict_proba(sds.observable)
                rt = fit_time + (time.perf_counter() - t_inf)
                m = evaluate_predictions(
                    sds.privileged.y_true,
                    p,
                    p_oracle_info_matched=oracle_preds[sname]["O1_info_matched"],
                    p_oracle_privileged=oracle_preds[sname]["O1_privileged"],
                )
                m["parameters"] = n_params
                m["runtime_seconds"] = rt
                split_seed_metrics[sname].append(m)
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
                if sname in split_seed_preds:
                    split_seed_preds[sname][arch].append(p)

        for sname in eval_splits:
            results_by_split[sname][arch] = _aggregate_seed_metrics(split_seed_metrics[sname])

    # 4. World-level paired bootstrap on seed-averaged per-world losses (NO ensemble-averaging artifact)
    y_dev = dev_ds.privileged.y_true
    y_unseen = dev_unseen_ds.privileged.y_true
    p_info_dev = oracle_preds["dev"]["O1_info_matched"]
    p_priv_dev = oracle_preds["dev"]["O1_privileged"]
    p_info_unseen = oracle_preds["dev_unseen"]["O1_info_matched"]

    paired_comparisons = {
        "dev_M1_deepsets_vs_M1_flat_concat_kl_priv": paired_world_bootstrap_multiseed(
            y_dev, split_seed_preds["dev"]["M1_deepsets"], split_seed_preds["dev"]["M1_flat_concat"], "kl", p_ref=p_priv_dev, n_resamples=n_boot
        ),
        "dev_M1_deepsets_vs_M1_flat_concat_brier": paired_world_bootstrap_multiseed(
            y_dev, split_seed_preds["dev"]["M1_deepsets"], split_seed_preds["dev"]["M1_flat_concat"], "brier", n_resamples=n_boot
        ),
        "dev_M1_history_only_vs_B1_raw_kl_info": paired_world_bootstrap_multiseed(
            y_dev, split_seed_preds["dev"]["M1_history_only"], split_seed_preds["dev"]["B1_raw_neural"], "kl", p_ref=p_info_dev, n_resamples=n_boot
        ),
        "dev_M1_history_only_vs_B3_EB_kl_info": paired_world_bootstrap_multiseed(
            y_dev, split_seed_preds["dev"]["M1_history_only"], split_seed_preds["dev"]["B3_EB_indep_bayes"], "kl", p_ref=p_info_dev, n_resamples=n_boot
        ),
        "dev_unseen_M1_history_only_vs_M1_deepsets_kl_info": paired_world_bootstrap_multiseed(
            y_unseen, split_seed_preds["dev_unseen"]["M1_history_only"], split_seed_preds["dev_unseen"]["M1_deepsets"], "kl", p_ref=p_info_unseen, n_resamples=n_boot
        ),
        "dev_unseen_M1_history_only_vs_B3_EB_kl_info": paired_world_bootstrap_multiseed(
            y_unseen, split_seed_preds["dev_unseen"]["M1_history_only"], split_seed_preds["dev_unseen"]["B3_EB_indep_bayes"], "kl", p_ref=p_info_unseen, n_resamples=n_boot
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
            "train": train_ds.manifest.to_dict(),
            "dev": dev_ds.manifest.to_dict(),
            "dev_unseen": dev_unseen_ds.manifest.to_dict(),
            "dev_rel_shift": dev_shift_ds.manifest.to_dict(),
        },
        "parameter_counts": parameter_counts,
        "results_by_split": results_by_split,
        "paired_bootstrap_dev": paired_comparisons,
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
                sname: {
                    mname: {
                        "brier": mres["brier_mean"],
                        "nll": mres["nll_mean"],
                        "kl_to_info_matched": mres["kl_to_info_matched_mean"],
                        "ece_uniform_15": mres["ece_uniform_15_mean"],
                    }
                    for mname, mres in sres.items()
                }
                for sname, sres in results_by_split.items()
            },
            runtime_seconds=total_runtime,
            seed=seeds,
            parameter_counts=parameter_counts,
            artifacts={"summary_json": str(summary_path), "per_seed_csv": str(csv_path)},
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1 Epistemic Contextualization Dev Pilot.")
    parser.add_argument("--config", type=str, default="configs/experiments/e1_pilot.yaml")
    parser.add_argument("--smoke", action="store_true", help="Run fast CI smoke check.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cpu/cuda/mps).")
    args = parser.parse_args()
    summary = run_e1_pilot(config_path=args.config, smoke=args.smoke, device_override=args.device)
    print(f"[{summary['experiment_id']}] Completed in {summary['runtime_seconds']:.2f}s (PRELIMINARY RESULT - dev splits only)")
    for mname, res in summary["results_by_split"]["dev"].items():
        print(
            f"  dev | {mname:22s} | Brier={res['brier_mean']:.4f} | NLL={res['nll_mean']:.4f} | "
            f"KL(info)={res['kl_to_info_matched_mean']:.4f} | Params={res['parameters']}"
        )


if __name__ == "__main__":
    main()
