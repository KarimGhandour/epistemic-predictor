"""E2-PROVENANCE-003 & E2-LATENT-GRAPH-001 — Phase P1.3 & Phase P3 Audit Experiments.

Development-only audit covering:
1. Provenance visibility benchmark across {100%, 75%, 50%, 25%, 0%} MCAR + MNAR informative
   missingness + exploratory 20% misattributed provenance, with strict hidden-provenance
   anti-leakage masking (mask_hidden_provenance_source_ids=True).
2. Model comparisons: O1_privileged, O2_single_world, B4_indep_bayes, B5_classical_cluster_bayes,
   B5_fitted_copy_cluster_bayes, B5_fallback_hybrid (mandatory fallback baseline),
   M1_history_only, M2_cluster_aware, M2_cluster_rawsize, M2_mixed_provenance, M3_set_attention.
3. Strong-bloc vs. weak-bloc correlated regimes (verifying Berti-Equille 2026 identifiability
   distinction under exact c=1.0 and noisy c=0.80 duplication).
4. E2-LATENT-GRAPH-001: Exact latent provenance marginalization P(Y|E) = sum_G P(Y|E,G)P(G|E)
   for tractable small worlds (n <= 6) across 100%, 50%, and 0% observed provenance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epistemic.evaluation.metrics import (
    crossed_world_seed_bootstrap,
    duplication_sensitivity,
    evaluate_predictions,
    excess_brier_decomposition,
    tail_risk_audit,
)
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.latent_graph import exact_latent_provenance_batch
from epistemic.oracle.references import o1_privileged_predict, o2_single_world_predict
from epistemic.predictors.classical import (
    ClassicalClusterBayesPredictor,
    EmpiricalBayesIndependentPredictor,
    HybridFallbackClusterPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    concat_world_datasets,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "brier",
        "nll",
        "accuracy",
        "kl_to_info_matched",
        "kl_to_privileged",
        "expected_excess_brier_o2",
        "ece_uniform_15",
        "cal_slope",
        "aurc",
        "hcer_090",
        "hc_fraction_090",
        "runtime_seconds",
    ]
    out: dict[str, Any] = {
        "n_seeds": len(rows),
        "parameters": int(rows[0]["parameters"]),
        "hc_count_090_mean": float(np.mean([r["hc_count_090"] for r in rows])),
        "hc_errors_090_mean": float(np.mean([r["hc_errors_090"] for r in rows])),
    }
    for k in keys:
        vals = np.array([r.get(k, float("nan")) for r in rows], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        out[f"{k}_mean"] = float(np.mean(fin)) if fin.size > 0 else float("nan")
        out[f"{k}_std"] = float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0
    return out


def run_provenance_audit(smoke: bool = False, device: str = "auto") -> dict[str, Any]:
    t_total = time.perf_counter()
    if smoke:
        exp_id = "E2-PROVENANCE-SMOKE"
        lg_id = "E2-LATENT-GRAPH-SMOKE"
        n_train, n_dev, n_dup, n_small = 300, 120, 80, 40
        seeds = [0, 1]
        epochs = 5
        n_boot = 200
        copy_counts = (1, 4, 8)
    else:
        exp_id = "E2-PROVENANCE-003"
        lg_id = "E2-LATENT-GRAPH-001"
        n_train, n_dev, n_dup, n_small = 2500, 800, 400, 150
        seeds = [0, 1, 2, 3, 4]
        epochs = 30
        n_boot = 1000
        copy_counts = (1, 2, 4, 8, 16)

    data_seed = 2027
    pool = create_source_pool("e2_audit_pool", 32, seed=data_seed, beta_alpha=2.0, beta_beta=1.5)

    base_dep = dict(
        dataset_name="e2_provenance_audit",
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
        mask_hidden_provenance_source_ids=True,
    )

    # Training splits: (a) 100% observed provenance, (b) mixed provenance across {100, 75, 50, 25, 0}%
    train_obs100 = generate_world_dataset(
        WorldGeneratorConfig(**base_dep, n_worlds=n_train, provenance_visibility="observed"),
        split_name="train_obs100", seed=data_seed, source_pool=pool, world_id_offset=0,
    )
    mix_n = n_train // 5
    mix_parts = [
        generate_world_dataset(
            WorldGeneratorConfig(**base_dep, n_worlds=mix_n, provenance_visibility="observed"),
            split_name="mix_100", seed=data_seed + 1, source_pool=pool, world_id_offset=0,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.75,
            ),
            split_name="mix_75", seed=data_seed + 2, source_pool=pool, world_id_offset=mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="mix_50", seed=data_seed + 3, source_pool=pool, world_id_offset=2 * mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.25,
            ),
            split_name="mix_25", seed=data_seed + 4, source_pool=pool, world_id_offset=3 * mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(**base_dep, n_worlds=n_train - 4 * mix_n, provenance_visibility="hidden"),
            split_name="mix_00", seed=data_seed + 5, source_pool=pool, world_id_offset=4 * mix_n,
        ),
    ]
    train_mixed = concat_world_datasets(mix_parts, split_name="train_mixed_prov", dataset_name="e2_provenance_audit")

    # Evaluation visibility grid: 100%, 75%, 50%, 25%, 0% MCAR + MNAR informative + 20% misattributed
    eval_splits = {
        "vis_100_obs": generate_world_dataset(
            WorldGeneratorConfig(**base_dep, n_worlds=n_dev, provenance_visibility="observed"),
            split_name="vis_100_obs", seed=data_seed, source_pool=pool, world_id_offset=10000,
        ),
        "vis_75_mcar": generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=n_dev, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.75,
            ),
            split_name="vis_75_mcar", seed=data_seed, source_pool=pool, world_id_offset=11000,
        ),
        "vis_50_mcar": generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=n_dev, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="vis_50_mcar", seed=data_seed, source_pool=pool, world_id_offset=12000,
        ),
        "vis_25_mcar": generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=n_dev, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.25,
            ),
            split_name="vis_25_mcar", seed=data_seed, source_pool=pool, world_id_offset=13000,
        ),
        "vis_00_hidden": generate_world_dataset(
            WorldGeneratorConfig(**base_dep, n_worlds=n_dev, provenance_visibility="hidden"),
            split_name="vis_00_hidden", seed=data_seed, source_pool=pool, world_id_offset=14000,
        ),
        "vis_mnar_large": generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=n_dev, provenance_visibility="partial",
                provenance_masking_mode="mnar_large_clusters", partial_provenance_keep_prob=0.75,
            ),
            split_name="vis_mnar_large", seed=data_seed, source_pool=pool, world_id_offset=15000,
        ),
        "vis_misattr_20": generate_world_dataset(
            WorldGeneratorConfig(
                **base_dep, n_worlds=n_dev, provenance_visibility="observed",
                misattribute_provenance_prob=0.20,
            ),
            split_name="vis_misattr_20", seed=data_seed, source_pool=pool, world_id_offset=16000,
        ),
    }

    empirical_prov_rates = {
        sname: float(np.mean(sds.observable.provenance_known[sds.observable.mask]))
        for sname, sds in eval_splits.items()
    }

    oracles = {
        sname: {
            "O1_privileged": o1_privileged_predict(sds.observable, sds.privileged),
            "O2_single_world": o2_single_world_predict(sds.observable, respect_provenance_known=True),
        }
        for sname, sds in eval_splits.items()
    }

    # Strong-bloc vs weak-bloc duplication suites (permuted!)
    bloc_suites = {
        "weak_bloc_exact": generate_duplication_stress_suite(
            n_dup, 3, copy_counts=copy_counts, copy_prob=1.0, seed=data_seed + 30,
            source_pool=pool, permute_reports=True, bloc_strength_mode="weak_bloc",
        ),
        "strong_bloc_exact": generate_duplication_stress_suite(
            n_dup, 3, copy_counts=copy_counts, copy_prob=1.0, seed=data_seed + 31,
            source_pool=pool, permute_reports=True, bloc_strength_mode="strong_bloc",
        ),
        "weak_bloc_noisy080": generate_duplication_stress_suite(
            n_dup, 3, copy_counts=copy_counts, copy_prob=0.80, seed=data_seed + 32,
            source_pool=pool, permute_reports=True, bloc_strength_mode="weak_bloc",
        ),
        "strong_bloc_noisy080": generate_duplication_stress_suite(
            n_dup, 3, copy_counts=copy_counts, copy_prob=0.80, seed=data_seed + 33,
            source_pool=pool, permute_reports=True, bloc_strength_mode="strong_bloc",
        ),
    }
    bloc_oracles = {
        bname: {k: o2_single_world_predict(ds.observable, respect_provenance_known=True) for k, ds in suite.items()}
        for bname, suite in bloc_suites.items()
    }

    results_by_split: dict[str, dict[str, Any]] = {s: {} for s in eval_splits}
    bloc_results: dict[str, dict[str, dict[str, Any]]] = {b: {} for b in bloc_suites}
    seed_preds: dict[str, dict[str, list[np.ndarray]]] = {s: {} for s in eval_splits}
    per_seed_records: list[dict[str, Any]] = []

    def _eval_and_pack(sname: str, p: np.ndarray, params: int, rt: float) -> dict[str, Any]:
        sds = eval_splits[sname]
        o2 = oracles[sname]["O2_single_world"]
        o1 = oracles[sname]["O1_privileged"]
        m = evaluate_predictions(sds.privileged.y_true, p, p_oracle_info_matched=o2, p_oracle_privileged=o1)
        m["expected_excess_brier_o2"] = excess_brier_decomposition(sds.privileged.y_true, p, o2)["expected_excess_brier"]
        m["parameters"] = params
        m["runtime_seconds"] = rt
        return m

    # 1. Oracles
    for oname in ("O1_privileged", "O2_single_world"):
        for sname in eval_splits:
            p = oracles[sname][oname]
            results_by_split[sname][oname] = _agg([_eval_and_pack(sname, p, 0, 0.0)])
            seed_preds[sname][oname] = [p]

    for bname, suite in bloc_suites.items():
        bloc_results[bname]["O2_single_world"] = {}
        p1 = bloc_oracles[bname][1]
        for k in copy_counts:
            pk = bloc_oracles[bname][k]
            ev = evaluate_predictions(suite[k].privileged.y_true, pk, p_oracle_info_matched=pk)
            ta = tail_risk_audit(suite[k].privileged.y_true, pk, p_ref=pk)
            bloc_results[bname]["O2_single_world"][str(k)] = {
                "accuracy": ev["accuracy"],
                "brier": ev["brier"],
                "nll": ev["nll"],
                "kl_to_o2": 0.0,
                "mean_dk": duplication_sensitivity(p1, pk)["mean_dk"],
                "hcer_090": ta["by_threshold"]["0.90"]["hcer"],
                "hc_count_090": ta["by_threshold"]["0.90"]["hc_count"],
                "hc_errors_090": ta["by_threshold"]["0.90"]["hc_errors"],
            }

    # 2. Classical baselines: B4, B5 (known copy prob), B5_fitted_copy, and mandatory fallback hybrid (B5 + M1_history_only)
    m1_for_fallback = TorchEpistemicPredictor(
        "M1_history_only",
        NeuralTrainConfig(epochs=epochs, batch_size=64, lr=3e-3, weight_decay=1e-4, hidden_dim=64, seed=0, device=device),
    )
    classical_list = [
        (EmpiricalBayesIndependentPredictor(name="B4_indep_bayes"), train_obs100),
        (ClassicalClusterBayesPredictor(name="B5_classical_cluster_bayes", fit_copy_prob=False), train_obs100),
        (ClassicalClusterBayesPredictor(name="B5_fitted_copy_cluster_bayes", fit_copy_prob=True), train_obs100),
        (
            HybridFallbackClusterPredictor(
                ClassicalClusterBayesPredictor(fit_copy_prob=False),
                m1_for_fallback,
                mode="interpolate_logodds",
                name="B5_fallback_hybrid",
            ),
            train_mixed,
        ),
    ]
    for model, tr_ds in classical_list:
        t0 = time.perf_counter()
        model.fit(tr_ds.observable, tr_ds.privileged.y_true)
        fit_t = time.perf_counter() - t0
        n_params = model.count_parameters()
        for sname, sds in eval_splits.items():
            t_inf = time.perf_counter()
            p = model.predict_proba(sds.observable)
            rt = fit_t + (time.perf_counter() - t_inf)
            m = _eval_and_pack(sname, p, n_params, rt)
            results_by_split[sname][model.name] = _agg([m])
            seed_preds[sname][model.name] = [p]
            per_seed_records.append({"split": sname, "model": model.name, "seed": -1, **{k: v for k, v in m.items() if k != "reliability_bins"}})

        for bname, suite in bloc_suites.items():
            bloc_results[bname][model.name] = {}
            p1 = model.predict_proba(suite[1].observable)
            for k in copy_counts:
                pk = model.predict_proba(suite[k].observable)
                o2k = bloc_oracles[bname][k]
                ev = evaluate_predictions(suite[k].privileged.y_true, pk, p_oracle_info_matched=o2k)
                ta = tail_risk_audit(suite[k].privileged.y_true, pk, p_ref=o2k)
                bloc_results[bname][model.name][str(k)] = {
                    "accuracy": ev["accuracy"],
                    "brier": ev["brier"],
                    "nll": ev["nll"],
                    "kl_to_o2": ev["kl_to_info_matched"],
                    "mean_dk": duplication_sensitivity(p1, pk)["mean_dk"],
                    "hcer_090": ta["by_threshold"]["0.90"]["hcer"],
                    "hc_count_090": ta["by_threshold"]["0.90"]["hc_count"],
                    "hc_errors_090": ta["by_threshold"]["0.90"]["hc_errors"],
                }

    # 3. Neural models: M1_history_only, M2_cluster_aware (obs100), M2_cluster_rawsize (obs100),
    #    M2_mixed_provenance (mixed), M3_set_attention (mixed)
    neural_specs = [
        ("M1_history_only", "M1_history_only", train_mixed),
        ("M2_cluster_aware", "M2_cluster_aware", train_obs100),
        ("M2_cluster_rawsize", "M2_cluster_rawsize", train_obs100),
        ("M2_mixed_provenance", "M2_mixed_provenance", train_mixed),
        ("M3_set_attention", "M3_set_attention", train_mixed),
    ]
    trained_for_small: dict[str, list[TorchEpistemicPredictor]] = {}
    for label, arch, tr_ds in neural_specs:
        split_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in eval_splits}
        for s in eval_splits:
            seed_preds[s][label] = []
        bloc_seed_rows: dict[str, dict[int, list[dict[str, float]]]] = {
            b: {k: [] for k in copy_counts} for b in bloc_suites
        }
        trained_for_small[label] = []

        for seed in seeds:
            t0 = time.perf_counter()
            model = TorchEpistemicPredictor(
                arch=arch,
                name=label,
                train_config=NeuralTrainConfig(
                    epochs=epochs, batch_size=128, lr=3e-3, weight_decay=1e-4,
                    hidden_dim=64, seed=seed, device=device,
                ),
            )
            model.fit(tr_ds.observable, tr_ds.privileged.y_true)
            fit_t = time.perf_counter() - t0
            print(f"  [progress] {label} seed={seed} fit={fit_t:.1f}s", flush=True)
            n_params = model.count_parameters()
            trained_for_small[label].append(model)

            for sname, sds in eval_splits.items():
                t_inf = time.perf_counter()
                p = model.predict_proba(sds.observable)
                rt = fit_t + (time.perf_counter() - t_inf)
                m = _eval_and_pack(sname, p, n_params, rt)
                split_rows[sname].append(m)
                seed_preds[sname][label].append(p)
                per_seed_records.append({"split": sname, "model": label, "seed": seed, **{k: v for k, v in m.items() if k != "reliability_bins"}})

            for bname, suite in bloc_suites.items():
                p1 = model.predict_proba(suite[1].observable)
                for k in copy_counts:
                    pk = model.predict_proba(suite[k].observable)
                    o2k = bloc_oracles[bname][k]
                    ev = evaluate_predictions(suite[k].privileged.y_true, pk, p_oracle_info_matched=o2k)
                    ta = tail_risk_audit(suite[k].privileged.y_true, pk, p_ref=o2k)
                    bloc_seed_rows[bname][k].append(
                        {
                            "accuracy": ev["accuracy"],
                            "brier": ev["brier"],
                            "nll": ev["nll"],
                            "kl_to_o2": ev["kl_to_info_matched"],
                            "mean_dk": duplication_sensitivity(p1, pk)["mean_dk"],
                            "hcer_090": float(ta["by_threshold"]["0.90"]["hcer"]),
                            "hc_count_090": float(ta["by_threshold"]["0.90"]["hc_count"]),
                            "hc_errors_090": float(ta["by_threshold"]["0.90"]["hc_errors"]),
                        }
                    )

        for sname in eval_splits:
            results_by_split[sname][label] = _agg(split_rows[sname])
        for bname in bloc_suites:
            bloc_results[bname][label] = {}
            for k in copy_counts:
                rows_k = bloc_seed_rows[bname][k]
                entry: dict[str, float] = {}
                for field in ("accuracy", "brier", "nll", "kl_to_o2", "mean_dk", "hcer_090", "hc_count_090", "hc_errors_090"):
                    vals = np.array([r[field] for r in rows_k], dtype=np.float64)
                    fin = vals[np.isfinite(vals)]
                    entry[field] = float(np.mean(fin)) if fin.size > 0 else float("nan")
                bloc_results[bname][label][str(k)] = entry

    # Crossed world x seed bootstrap on partial (50%) and hidden (0%) provenance
    crossed_boot = {
        "vis50_M2_mixed_vs_M2_obs_brier": crossed_world_seed_bootstrap(
            eval_splits["vis_50_mcar"].privileged.y_true,
            seed_preds["vis_50_mcar"]["M2_mixed_provenance"],
            seed_preds["vis_50_mcar"]["M2_cluster_aware"],
            "brier", n_resamples=n_boot,
        ),
        "vis50_M2_mixed_vs_B5_fallback_brier": crossed_world_seed_bootstrap(
            eval_splits["vis_50_mcar"].privileged.y_true,
            seed_preds["vis_50_mcar"]["M2_mixed_provenance"],
            seed_preds["vis_50_mcar"]["B5_fallback_hybrid"],
            "brier", n_resamples=n_boot,
        ),
        "vis50_M3_attn_vs_M2_mixed_brier": crossed_world_seed_bootstrap(
            eval_splits["vis_50_mcar"].privileged.y_true,
            seed_preds["vis_50_mcar"]["M3_set_attention"],
            seed_preds["vis_50_mcar"]["M2_mixed_provenance"],
            "brier", n_resamples=n_boot,
        ),
        "vis00_M2_mixed_vs_M2_obs_nll": crossed_world_seed_bootstrap(
            eval_splits["vis_00_hidden"].privileged.y_true,
            seed_preds["vis_00_hidden"]["M2_mixed_provenance"],
            seed_preds["vis_00_hidden"]["M2_cluster_aware"],
            "nll", n_resamples=n_boot,
        ),
        "vis00_M3_attn_vs_B5_fallback_brier": crossed_world_seed_bootstrap(
            eval_splits["vis_00_hidden"].privileged.y_true,
            seed_preds["vis_00_hidden"]["M3_set_attention"],
            seed_preds["vis_00_hidden"]["B5_fallback_hybrid"],
            "brier", n_resamples=n_boot,
        ),
    }

    # =========================================================================
    # Part 4: E2-LATENT-GRAPH-001 — Exact Latent Provenance Marginalization (n <= 6)
    # =========================================================================
    t_lg = time.perf_counter()
    small_base = dict(
        dataset_name="e2_latent_graph_small",
        mode="dependent",
        n_clusters_min=2,
        n_clusters_max=3,
        cluster_size_min=1,
        cluster_size_max=3,
        max_reports_pad=6,
        copy_prob_min=0.90,
        copy_prob_max=0.90,
        prior_pi=0.5,
        n_sources=32,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=5,
        history_max=25,
        mask_hidden_provenance_source_ids=True,
    )
    small_splits = {
        "small_vis100": generate_world_dataset(
            WorldGeneratorConfig(**small_base, n_worlds=n_small, provenance_visibility="observed"),
            split_name="small_vis100", seed=data_seed + 80, source_pool=pool, world_id_offset=20000,
        ),
        "small_vis50": generate_world_dataset(
            WorldGeneratorConfig(
                **small_base, n_worlds=n_small, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="small_vis50", seed=data_seed + 81, source_pool=pool, world_id_offset=21000,
        ),
        "small_vis00": generate_world_dataset(
            WorldGeneratorConfig(**small_base, n_worlds=n_small, provenance_visibility="hidden"),
            split_name="small_vis00", seed=data_seed + 82, source_pool=pool, world_id_offset=22000,
        ),
    }
    b4_small = classical_list[0][0]
    b5_small = classical_list[1][0]
    lg_results: dict[str, Any] = {}
    for sname, sds in small_splits.items():
        p_o1 = o1_privileged_predict(sds.observable, sds.privileged)
        p_o2 = o2_single_world_predict(sds.observable, respect_provenance_known=True)
        p_lg, lg_diag = exact_latent_provenance_batch(
            sds.observable, copy_prob_prior=0.90, crp_theta=1.0,
            history_mode="shared_cluster_history",
        )
        p_b4 = b4_small.predict_proba(sds.observable)
        p_b5 = b5_small.predict_proba(sds.observable)
        p_m2_mix = np.mean([m.predict_proba(sds.observable) for m in trained_for_small["M2_mixed_provenance"]], axis=0)
        p_m3_att = np.mean([m.predict_proba(sds.observable) for m in trained_for_small["M3_set_attention"]], axis=0)

        split_eval: dict[str, Any] = {
            "mean_n_reports": float(np.mean(np.sum(sds.observable.mask, axis=1))),
            "mean_graph_entropy_nats": float(np.mean(lg_diag["graph_entropy_nats"])),
            "mean_map_partition_prob": float(np.mean(lg_diag["map_partition_prob"])),
            "mean_consistent_partitions": float(np.mean(lg_diag["n_consistent_partitions"])),
            "models": {},
        }
        for mname, p_vec in (
            ("O1_privileged", p_o1),
            ("O4_latent_partition_exact", p_lg),
            ("O2_single_world_naive_unk", p_o2),
            ("B4_indep_bayes", p_b4),
            ("B5_classical_cluster_bayes", p_b5),
            ("M2_mixed_provenance_ens", p_m2_mix),
            ("M3_set_attention_ens", p_m3_att),
        ):
            ev = evaluate_predictions(
                sds.privileged.y_true, p_vec,
                p_oracle_info_matched=p_lg,
                p_oracle_privileged=p_o1,
            )
            split_eval["models"][mname] = {
                "brier": ev["brier"],
                "nll": ev["nll"],
                "accuracy": ev["accuracy"],
                "kl_to_latent_exact": ev["kl_to_info_matched"],
                "kl_to_privileged": ev["kl_to_privileged"],
                "hcer_090": ev["hcer_090"],
                "hc_count_090": ev["hc_count_090"],
                "hc_errors_090": ev["hc_errors_090"],
            }
        lg_results[sname] = split_eval
    lg_runtime = time.perf_counter() - t_lg

    total_runtime = time.perf_counter() - t_total
    summary = {
        "experiment_id": exp_id,
        "latent_graph_experiment_id": lg_id,
        "epistemic_label": "PRELIMINARY RESULT",
        "smoke": smoke,
        "runtime_seconds": round(total_runtime, 4),
        "empirical_provenance_rates": empirical_prov_rates,
        "results_by_split": results_by_split,
        "bloc_strength_duplication": bloc_results,
        "crossed_bootstrap": crossed_boot,
        "latent_graph_small_worlds": lg_results,
        "manifests": {
            "train_obs100": train_obs100.manifest.to_dict(),
            "train_mixed": train_mixed.manifest.to_dict(),
            **{k: v.manifest.to_dict() for k, v in eval_splits.items()},
        },
    }

    if not smoke:
        # Save E2-PROVENANCE-003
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
            config={"n_train": n_train, "n_dev": n_dev, "seeds": seeds, "epochs": epochs},
            dataset_manifests={k: v["sha256"] for k, v in summary["manifests"].items()},
            aggregate_metrics={
                s: {m: {"brier": r["brier_mean"], "nll": r["nll_mean"]} for m, r in sres.items()}
                for s, sres in results_by_split.items()
            },
            runtime_seconds=total_runtime - lg_runtime,
            seed=seeds,
            artifacts={"summary_json": str(summary_path), "per_seed_csv": str(csv_path)},
        )

        # Save E2-LATENT-GRAPH-001 separately
        lg_dir = Path("results") / lg_id
        lg_dir.mkdir(parents=True, exist_ok=True)
        lg_path = lg_dir / "summary.json"
        lg_payload = {
            "experiment_id": lg_id,
            "epistemic_label": "PRELIMINARY RESULT",
            "runtime_seconds": round(lg_runtime, 4),
            "results": lg_results,
            "manifests": {k: v.manifest.to_dict() for k, v in small_splits.items()},
        }
        lg_path.write_text(json.dumps(lg_payload, indent=2, sort_keys=True) + "\n")
        append_experiment_record(
            experiment_id=lg_id,
            status="PASSED",
            epistemic_label="PRELIMINARY RESULT",
            config={"n_small_worlds": n_small, "max_reports": 6, "crp_theta": 1.0, "copy_prob": 0.90},
            dataset_manifests={k: v.manifest.sha256 for k, v in small_splits.items()},
            aggregate_metrics=lg_results,
            runtime_seconds=lg_runtime,
            seed=data_seed,
            artifacts={"summary_json": str(lg_path)},
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2-PROVENANCE-003 & E2-LATENT-GRAPH-001.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    summary = run_provenance_audit(smoke=args.smoke, device=args.device)
    print(f"[{summary['experiment_id']}] Completed in {summary['runtime_seconds']:.2f}s")
    for sname in ("vis_100_obs", "vis_50_mcar", "vis_00_hidden", "vis_mnar_large"):
        print(f"  Split {sname} (obs_prov={summary['empirical_provenance_rates'][sname]:.2f}):")
        for mname, r in summary["results_by_split"][sname].items():
            print(f"    {mname:28s} | Brier={r['brier_mean']:.4f} | NLL={r['nll_mean']:.4f} | HCER90={r['hcer_090_mean']:.4f}")


if __name__ == "__main__":
    main()
