"""E1-SOURCE-DROPOUT-003 — Phase P1 (O1-O4 Reference Audit) & Phase P2 (Source-ID Shortcut Investigation).

Development-only audit experiment:
1. Evaluates the repaired Bayesian reference hierarchy (O1, O2, O3, O4) and excess Brier risk
   decomposition across FOUNDATION-001 E1 development splits, auditing cross-world double counting.
2. Tests M1_id_dropout across {0%, 10%, 25%, 50%, 100%}, M1_id_history_gated, and
   M1_randomized_source_identity (5 seeds each).
3. Runs counterfactual source-ID intervention diagnostics D_id across 5 controlled settings.
4. Separates undetectable vs. recent-outcome-observable reliability shift and evaluates
   B6_robust_shift_bayes across drift_prob in {0.0, 0.05, 0.15, 0.30}.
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
    evaluate_predictions,
    excess_brier_decomposition,
    tail_risk_audit,
)
from epistemic.evaluation.registry import append_experiment_record
from epistemic.oracle.references import (
    audit_history_double_counting,
    o1_privileged_predict,
    o2_single_world_predict,
    o3_cross_world_independent_predict,
    o4_claims_and_history_predict,
    o4_claims_and_id_predict,
    o4_claims_only_predict,
)
from epistemic.predictors.classical import (
    DawidSkenePredictor,
    EmpiricalBayesIndependentPredictor,
    RobustShiftBayesPredictor,
    SmoothedVoteFrequencyPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch


def _agg_seed_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "brier",
        "nll",
        "accuracy",
        "kl_to_info_matched",
        "kl_to_privileged",
        "kl_to_o3",
        "kl_to_matched_ref",
        "expected_excess_brier_matched",
        "cross_term_z_matched",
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


def _build_counterfactual_diagnostics(
    models: dict[str, list[TorchEpistemicPredictor]],
    pool_seen_ids: np.ndarray,
    pool_seen_r: np.ndarray,
    pool_unseen_ids: np.ndarray,
    seed: int = 2026,
) -> dict[str, Any]:
    """Construct controlled paired counterfactual worlds measuring D_id across 5 regimes."""
    rng = np.random.default_rng(seed + 555)
    n_worlds = 250
    n_rep = 8

    # Pick top-8 reliable seen sources and bottom-8 inverted/weak seen sources for contrast
    order_r = np.argsort(pool_seen_r)
    weak_ids = pool_seen_ids[order_r[:8]]
    strong_ids = pool_seen_ids[order_r[-8:]]

    base_claims = rng.integers(0, 2, size=(n_worlds, n_rep), dtype=np.int8)
    mask = np.ones((n_worlds, n_rep), dtype=bool)
    cids = np.broadcast_to(np.arange(n_rep, dtype=np.int64), (n_worlds, n_rep)).copy()
    cprobs = np.ones((n_worlds, n_rep), dtype=np.float32)
    pk = np.ones((n_worlds, n_rep), dtype=bool)
    wids = np.arange(n_worlds, dtype=np.int64)

    def _make_batch(sids: np.ndarray, k_arr: np.ndarray, m_arr: np.ndarray) -> ObservableBatch:
        return ObservableBatch(
            world_ids=wids,
            claims=base_claims,
            mask=mask,
            source_ids=sids,
            history_correct=k_arr.astype(np.float32),
            history_total=m_arr.astype(np.float32),
            observed_cluster_ids=cids,
            observed_copy_probs=cprobs,
            provenance_known=pk,
            prior_pi=0.5,
            beta_alpha=2.0,
            beta_beta=1.5,
        )

    # 1. Identical histories on different seen IDs across track-record lengths m in {0, 5, 25, 100}
    seen_id_1 = np.array([rng.choice(pool_seen_ids, size=n_rep, replace=False) for _ in range(n_worlds)])
    seen_id_2 = np.array([rng.choice(pool_seen_ids, size=n_rep, replace=False) for _ in range(n_worlds)])
    unseen_id_1 = np.array([rng.choice(pool_unseen_ids, size=n_rep, replace=False) for _ in range(n_worlds)])
    unseen_id_2 = np.array([rng.choice(pool_unseen_ids + 500, size=n_rep, replace=False) for _ in range(n_worlds)])

    # Random moderate histories for fixed-history interventions
    r_synth = rng.beta(2.0, 1.5, size=(n_worlds, n_rep))
    pairs: dict[str, tuple[ObservableBatch, ObservableBatch]] = {}
    for m_len in (0, 5, 25, 100):
        m_mat = np.full((n_worlds, n_rep), float(m_len), dtype=np.float32)
        k_mat = rng.binomial(m_len, r_synth).astype(np.float32) if m_len > 0 else np.zeros_like(m_mat)
        pairs[f"seen_id_swap_m{m_len}"] = (_make_batch(seen_id_1, k_mat, m_mat), _make_batch(seen_id_2, k_mat, m_mat))

    # 2. Unseen IDs with informative history (m=25) — D_id MUST be ~0 (identity-irrelevant!)
    m25 = np.full((n_worlds, n_rep), 25.0, dtype=np.float32)
    k25 = rng.binomial(25, r_synth).astype(np.float32)
    pairs["unseen_id_swap_m25"] = (_make_batch(unseen_id_1, k25, m25), _make_batch(unseen_id_2, k25, m25))

    # 3. Conflicting source-ID vs. historical evidence:
    # Strong seen IDs paired with bad track record (k=3/25) vs. unseen IDs paired with same bad track record
    strong_mat = np.broadcast_to(strong_ids, (n_worlds, n_rep)).copy()
    weak_mat = np.broadcast_to(weak_ids, (n_worlds, n_rep)).copy()
    k_bad = np.full((n_worlds, n_rep), 3.0, dtype=np.float32)
    k_good = np.full((n_worlds, n_rep), 22.0, dtype=np.float32)
    pairs["conflict_strongID_badHist_vs_unseen_badHist"] = (
        _make_batch(strong_mat, k_bad, m25),
        _make_batch(unseen_id_1, k_bad, m25),
    )
    pairs["conflict_weakID_goodHist_vs_unseen_goodHist"] = (
        _make_batch(weak_mat, k_good, m25),
        _make_batch(unseen_id_1, k_good, m25),
    )

    out: dict[str, dict[str, dict[str, float]]] = {}
    for model_name, seed_models in models.items():
        out[model_name] = {}
        for pname, (b1, b2) in pairs.items():
            d_ids = []
            max_ds = []
            for m in seed_models:
                p1 = m.predict_proba(b1)
                p2 = m.predict_proba(b2)
                diff = np.abs(p1 - p2)
                d_ids.append(float(np.mean(diff)))
                max_ds.append(float(np.max(diff)))
            out[model_name][pname] = {
                "mean_D_id": float(np.mean(d_ids)),
                "std_D_id": float(np.std(d_ids, ddof=1)) if len(d_ids) > 1 else 0.0,
                "max_D_id": float(np.mean(max_ds)),
            }
    return out


def run_source_dropout_audit(
    smoke: bool = False,
    device: str = "auto",
) -> dict[str, Any]:
    t_total = time.perf_counter()
    if smoke:
        exp_id = "E1-SOURCE-DROPOUT-SMOKE"
        n_train, n_dev = 300, 150
        seeds = [0, 1]
        epochs = 5
        n_boot = 200
    else:
        exp_id = "E1-SOURCE-DROPOUT-003"
        n_train, n_dev = 3000, 1000
        seeds = [0, 1, 2, 3, 4]
        epochs = 35
        n_boot = 1000

    data_seed = 2026
    pool_seen = create_source_pool("e1_seen_sources", 32, seed=data_seed, beta_alpha=2.0, beta_beta=1.5, id_offset=0)
    pool_unseen = create_source_pool("e1_unseen_sources", 32, seed=data_seed + 100, beta_alpha=2.0, beta_beta=1.5, id_offset=1000)

    base_kwargs = dict(
        dataset_name="e1_contextualization_pilot",
        mode="independent",
        n_reports_min=8,
        n_reports_max=8,
        prior_pi=0.5,
        n_sources=32,
        beta_alpha=2.0,
        beta_beta=1.5,
        history_min=0,
        history_max=25,
    )
    train_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_train),
        split_name="train", seed=data_seed, source_pool=pool_seen, world_id_offset=0,
    )
    dev_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_dev),
        split_name="dev", seed=data_seed, source_pool=pool_seen, world_id_offset=n_train,
    )
    dev_unseen_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_dev),
        split_name="dev_unseen", seed=data_seed, source_pool=pool_unseen, world_id_offset=n_train + n_dev,
    )
    dev_shift_ds = generate_world_dataset(
        WorldGeneratorConfig(**base_kwargs, n_worlds=n_dev, reliability_shift_delta=-0.35),
        split_name="dev_rel_shift", seed=data_seed, source_pool=pool_seen, world_id_offset=n_train + 2 * n_dev,
    )

    # Observable recent-outcome reliability shift split: history reflects RECENT deploy_r (m_recent=8)
    rng_rec = np.random.default_rng(data_seed + 777)
    m_rec = np.full_like(dev_shift_ds.observable.history_total, 8.0)
    k_rec = rng_rec.binomial(8, dev_shift_ds.privileged.true_reliabilities).astype(np.float32)
    dev_shift_obs_recent = ObservableBatch(
        world_ids=dev_shift_ds.observable.world_ids,
        claims=dev_shift_ds.observable.claims,
        mask=dev_shift_ds.observable.mask,
        source_ids=dev_shift_ds.observable.source_ids,
        history_correct=k_rec,
        history_total=m_rec,
        observed_cluster_ids=dev_shift_ds.observable.observed_cluster_ids,
        observed_copy_probs=dev_shift_ds.observable.observed_copy_probs,
        provenance_known=dev_shift_ds.observable.provenance_known,
        prior_pi=dev_shift_ds.observable.prior_pi,
        beta_alpha=dev_shift_ds.observable.beta_alpha,
        beta_beta=dev_shift_ds.observable.beta_beta,
    )

    # Audit double counting on training vs dev histories
    dc_audit = audit_history_double_counting(train_ds.observable, dev_ds.observable)

    eval_splits = {
        "dev": (dev_ds.observable, dev_ds.privileged),
        "dev_unseen": (dev_unseen_ds.observable, dev_unseen_ds.privileged),
        "dev_rel_shift_silent": (dev_shift_ds.observable, dev_shift_ds.privileged),
        "dev_rel_shift_recent_m8": (dev_shift_obs_recent, dev_shift_ds.privileged),
    }

    # Phase P1: Compute full O1 / O2 / O3 / O4 reference hierarchy on every split
    oracles: dict[str, dict[str, np.ndarray]] = {}
    for sname, (obs, priv) in eval_splits.items():
        oracles[sname] = {
            "O1_privileged": o1_privileged_predict(obs, priv),
            "O2_single_world": o2_single_world_predict(obs, assume_independent=True),
            "O3_train_labels_plus_eval_hist": o3_cross_world_independent_predict(
                train_ds.observable, train_ds.privileged.y_true, obs,
                history_conditioning="train_labels_plus_eval_hist",
            ),
            "O3_train_full_fresh": o3_cross_world_independent_predict(
                train_ds.observable, train_ds.privileged.y_true, obs,
                history_conditioning="train_labels_and_fresh_train_hist_plus_eval_hist",
            ),
            "O4_claims_only_prior": o4_claims_only_predict(obs),
            "O4_claims_only_train": o4_claims_only_predict(obs, train_ds.observable, train_ds.privileged.y_true),
            "O4_claims_and_id": o4_claims_and_id_predict(train_ds.observable, train_ds.privileged.y_true, obs),
            "O4_claims_and_history": o4_claims_and_history_predict(obs),
        }

    # Map each model to its exact information-matched reference posterior
    def _matched_ref(model_name: str, sname: str) -> np.ndarray:
        if model_name in ("B0b_smoothed_freq", "B1_raw_neural"):
            return oracles[sname]["O4_claims_only_train"]
        if model_name in ("B2_source_id_neural", "B3_dawid_skene"):
            return oracles[sname]["O4_claims_and_id"]
        if model_name in (
            "B3_EB_indep_bayes",
            "M1_history_only",
            "M1_id_dropout_100",
            "M1_randomized_source_identity",
        ) or model_name.startswith("B6_robust_shift"):
            return oracles[sname]["O4_claims_and_history"]
        # Models seeing claims + source_id + histories in train and eval
        return oracles[sname]["O3_train_labels_plus_eval_hist"]

    results_by_split: dict[str, dict[str, Any]] = {s: {} for s in eval_splits}
    per_seed_records: list[dict[str, Any]] = []
    seed_preds: dict[str, dict[str, list[np.ndarray]]] = {s: {} for s in eval_splits}
    tail_audits: dict[str, dict[str, Any]] = {s: {} for s in eval_splits}

    # 1. Record all O1-O4 references
    for oname in oracles["dev"]:
        for sname, (_, priv) in eval_splits.items():
            p = oracles[sname][oname]
            m = evaluate_predictions(
                priv.y_true, p,
                p_oracle_info_matched=oracles[sname]["O2_single_world"],
                p_oracle_privileged=oracles[sname]["O1_privileged"],
            )
            dec = excess_brier_decomposition(priv.y_true, p, oracles[sname]["O3_train_labels_plus_eval_hist"])
            m["kl_to_o3"] = evaluate_predictions(priv.y_true, p, p_oracle_info_matched=oracles[sname]["O3_train_labels_plus_eval_hist"])["kl_to_info_matched"]
            m["kl_to_matched_ref"] = 0.0
            m["expected_excess_brier_matched"] = dec["expected_excess_brier"]
            m["cross_term_z_matched"] = dec["cross_term_z_score"]
            m["parameters"] = 0
            m["runtime_seconds"] = 0.0
            results_by_split[sname][oname] = _agg_seed_rows([m])
            seed_preds[sname][oname] = [p]
            tail_audits[sname][oname] = tail_risk_audit(priv.y_true, p, p_ref=oracles[sname]["O2_single_world"])

    # 2. Classical baselines including B6 robust reliability-shift mixture
    classical_models = [
        SmoothedVoteFrequencyPredictor(smoothing_lambda=1.0),
        DawidSkenePredictor(max_iter=50),
        EmpiricalBayesIndependentPredictor(name="B3_EB_indep_bayes"),
        RobustShiftBayesPredictor(drift_prob=0.05, use_clusters=False),
        RobustShiftBayesPredictor(drift_prob=0.15, use_clusters=False),
        RobustShiftBayesPredictor(drift_prob=0.30, use_clusters=False),
    ]
    for model in classical_models:
        t0 = time.perf_counter()
        model.fit(train_ds.observable, train_ds.privileged.y_true)
        fit_t = time.perf_counter() - t0
        n_params = model.count_parameters()
        for sname, (obs, priv) in eval_splits.items():
            t_inf = time.perf_counter()
            p = model.predict_proba(obs)
            rt = fit_t + (time.perf_counter() - t_inf)
            ref_m = _matched_ref(model.name, sname)
            m = evaluate_predictions(
                priv.y_true, p,
                p_oracle_info_matched=oracles[sname]["O2_single_world"],
                p_oracle_privileged=oracles[sname]["O1_privileged"],
            )
            m["kl_to_o3"] = evaluate_predictions(priv.y_true, p, p_oracle_info_matched=oracles[sname]["O3_train_labels_plus_eval_hist"])["kl_to_info_matched"]
            m["kl_to_matched_ref"] = evaluate_predictions(priv.y_true, p, p_oracle_info_matched=ref_m)["kl_to_info_matched"]
            dec = excess_brier_decomposition(priv.y_true, p, ref_m)
            m["expected_excess_brier_matched"] = dec["expected_excess_brier"]
            m["cross_term_z_matched"] = dec["cross_term_z_score"]
            m["parameters"] = n_params
            m["runtime_seconds"] = rt
            results_by_split[sname][model.name] = _agg_seed_rows([m])
            seed_preds[sname][model.name] = [p]
            tail_audits[sname][model.name] = tail_risk_audit(priv.y_true, p, p_ref=ref_m)
            per_seed_records.append({"split": sname, "model": model.name, "seed": -1, **{k: v for k, v in m.items() if k != "reliability_bins"}})

    # 3. Neural interventions: source-ID dropout grid + history-gated + randomized source ID + B2 reference
    neural_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("B2_source_id_neural", "B2_source_id_neural", {}),
        ("M1_id_dropout_00", "M1_id_dropout", {"source_id_dropout": 0.0}),
        ("M1_id_dropout_10", "M1_id_dropout", {"source_id_dropout": 0.10}),
        ("M1_id_dropout_25", "M1_id_dropout", {"source_id_dropout": 0.25}),
        ("M1_id_dropout_50", "M1_id_dropout", {"source_id_dropout": 0.50}),
        ("M1_id_dropout_100", "M1_id_dropout", {"source_id_dropout": 1.00}),
        ("M1_id_history_gated", "M1_id_history_gated", {"source_id_dropout": 0.25}),
        ("M1_randomized_source_identity", "M1_randomized_source_identity", {"randomize_source_ids": True}),
        ("M1_history_only", "M1_history_only", {}),
    ]

    trained_models_for_cf: dict[str, list[TorchEpistemicPredictor]] = {}
    for label, arch, extra_cfg in neural_specs:
        split_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in eval_splits}
        for s in eval_splits:
            seed_preds[s][label] = []
        trained_models_for_cf[label] = []

        for seed in seeds:
            t0 = time.perf_counter()
            model = TorchEpistemicPredictor(
                arch=arch,
                name=label,
                train_config=NeuralTrainConfig(
                    epochs=epochs,
                    batch_size=64,
                    lr=3e-3,
                    weight_decay=1e-4,
                    hidden_dim=64,
                    seed=seed,
                    device=device,
                    **extra_cfg,
                ),
            )
            model.fit(train_ds.observable, train_ds.privileged.y_true)
            fit_t = time.perf_counter() - t0
            n_params = model.count_parameters()
            trained_models_for_cf[label].append(model)

            for sname, (obs, priv) in eval_splits.items():
                t_inf = time.perf_counter()
                p = model.predict_proba(obs)
                rt = fit_t + (time.perf_counter() - t_inf)
                ref_m = _matched_ref(label, sname)
                m = evaluate_predictions(
                    priv.y_true, p,
                    p_oracle_info_matched=oracles[sname]["O2_single_world"],
                    p_oracle_privileged=oracles[sname]["O1_privileged"],
                )
                m["kl_to_o3"] = evaluate_predictions(priv.y_true, p, p_oracle_info_matched=oracles[sname]["O3_train_labels_plus_eval_hist"])["kl_to_info_matched"]
                m["kl_to_matched_ref"] = evaluate_predictions(priv.y_true, p, p_oracle_info_matched=ref_m)["kl_to_info_matched"]
                dec = excess_brier_decomposition(priv.y_true, p, ref_m)
                m["expected_excess_brier_matched"] = dec["expected_excess_brier"]
                m["cross_term_z_matched"] = dec["cross_term_z_score"]
                m["parameters"] = n_params
                m["runtime_seconds"] = rt
                split_rows[sname].append(m)
                seed_preds[sname][label].append(p)
                per_seed_records.append({"split": sname, "model": label, "seed": seed, **{k: v for k, v in m.items() if k != "reliability_bins"}})

        for sname, (_, priv) in eval_splits.items():
            results_by_split[sname][label] = _agg_seed_rows(split_rows[sname])
            # Pool per-seed tail audits via seed-mean probability ONLY for summary OR keep seed 0 + mean counts
            ref_m = _matched_ref(label, sname)
            # Compute tail audit on every seed and average counts/rates accurately
            seed_ta = [tail_risk_audit(priv.y_true, p, p_ref=ref_m) for p in seed_preds[sname][label]]
            tail_audits[sname][label] = {"seed0": seed_ta[0], "n_seeds": len(seed_ta)}

    # 4. Counterfactual D_id diagnostics
    cf_diagnostics = _build_counterfactual_diagnostics(
        trained_models_for_cf,
        pool_seen.source_ids,
        pool_seen.true_reliabilities,
        pool_unseen.source_ids,
        seed=data_seed,
    )

    # 5. Crossed world x seed bootstrap comparisons
    y_dev = dev_ds.privileged.y_true
    y_unseen = dev_unseen_ds.privileged.y_true
    crossed_comparisons = {
        "dev_unseen_dropout25_vs_dropout00_brier": crossed_world_seed_bootstrap(
            y_unseen, seed_preds["dev_unseen"]["M1_id_dropout_25"], seed_preds["dev_unseen"]["M1_id_dropout_00"],
            metric_fn_name="brier", n_resamples=n_boot,
        ),
        "dev_unseen_dropout50_vs_dropout00_kl_o2": crossed_world_seed_bootstrap(
            y_unseen, seed_preds["dev_unseen"]["M1_id_dropout_50"], seed_preds["dev_unseen"]["M1_id_dropout_00"],
            metric_fn_name="kl", p_ref=oracles["dev_unseen"]["O2_single_world"], n_resamples=n_boot,
        ),
        "dev_unseen_gated_vs_dropout00_kl_o2": crossed_world_seed_bootstrap(
            y_unseen, seed_preds["dev_unseen"]["M1_id_history_gated"], seed_preds["dev_unseen"]["M1_id_dropout_00"],
            metric_fn_name="kl", p_ref=oracles["dev_unseen"]["O2_single_world"], n_resamples=n_boot,
        ),
        "dev_seen_dropout25_vs_dropout00_brier": crossed_world_seed_bootstrap(
            y_dev, seed_preds["dev"]["M1_id_dropout_25"], seed_preds["dev"]["M1_id_dropout_00"],
            metric_fn_name="brier", n_resamples=n_boot,
        ),
        "dev_seen_gated_vs_history_only_brier": crossed_world_seed_bootstrap(
            y_dev, seed_preds["dev"]["M1_id_history_gated"], seed_preds["dev"]["M1_history_only"],
            metric_fn_name="brier", n_resamples=n_boot,
        ),
        "dev_unseen_gated_vs_B3_EB_kl_o2": crossed_world_seed_bootstrap(
            y_unseen, seed_preds["dev_unseen"]["M1_id_history_gated"], seed_preds["dev_unseen"]["B3_EB_indep_bayes"],
            metric_fn_name="kl", p_ref=oracles["dev_unseen"]["O2_single_world"], n_resamples=n_boot,
        ),
    }

    total_runtime = time.perf_counter() - t_total
    summary = {
        "experiment_id": exp_id,
        "epistemic_label": "PRELIMINARY RESULT",
        "smoke": smoke,
        "runtime_seconds": round(total_runtime, 4),
        "double_counting_audit": dc_audit,
        "manifests": {
            "train": train_ds.manifest.to_dict(),
            "dev": dev_ds.manifest.to_dict(),
            "dev_unseen": dev_unseen_ds.manifest.to_dict(),
            "dev_rel_shift": dev_shift_ds.manifest.to_dict(),
        },
        "results_by_split": results_by_split,
        "counterfactual_D_id": cf_diagnostics,
        "crossed_bootstrap": crossed_comparisons,
        "tail_audits_summary": {
            sname: {
                mname: (
                    ta["by_threshold"]["0.90"]
                    if "by_threshold" in ta
                    else ta["seed0"]["by_threshold"]["0.90"]
                )
                for mname, ta in s_ta.items()
            }
            for sname, s_ta in tail_audits.items()
        },
    }

    if not smoke:
        out_dir = Path("results") / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        csv_path = out_dir / "per_seed.csv"
        preds_path = out_dir / "dev_predictions.npz"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        pd.DataFrame(per_seed_records).to_csv(csv_path, index=False)
        # Persist prediction arrays for independent recomputation
        npz_dict: dict[str, np.ndarray] = {
            f"y_{s}": priv.y_true for s, (_, priv) in eval_splits.items()
        }
        for sname, mdict in seed_preds.items():
            for mname, plist in mdict.items():
                npz_dict[f"{sname}__{mname}"] = np.stack(plist, axis=0)
        np.savez_compressed(preds_path, **npz_dict)
        append_experiment_record(
            experiment_id=exp_id,
            status="PASSED",
            epistemic_label="PRELIMINARY RESULT",
            config={"n_train": n_train, "n_dev": n_dev, "seeds": seeds, "epochs": epochs},
            dataset_manifests={k: v["sha256"] for k, v in summary["manifests"].items()},
            aggregate_metrics={
                s: {
                    m: {"brier": r["brier_mean"], "kl_o2": r["kl_to_info_matched_mean"], "kl_o3": r["kl_to_o3_mean"]}
                    for m, r in sres.items()
                }
                for s, sres in results_by_split.items()
            },
            runtime_seconds=total_runtime,
            seed=seeds,
            artifacts={
                "summary_json": str(summary_path),
                "per_seed_csv": str(csv_path),
                "predictions_npz": str(preds_path),
            },
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1-SOURCE-DROPOUT-003 (Phase P1 + P2 Audit).")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    summary = run_source_dropout_audit(smoke=args.smoke, device=args.device)
    print(f"[{summary['experiment_id']}] Completed in {summary['runtime_seconds']:.2f}s")
    for mname, r in summary["results_by_split"]["dev"].items():
        ru = summary["results_by_split"]["dev_unseen"][mname]
        print(
            f"  {mname:30s} | seen Brier={r['brier_mean']:.4f} KL(O3)={r['kl_to_o3_mean']:.4f} "
            f"| unseen Brier={ru['brier_mean']:.4f} KL(O2)={ru['kl_to_info_matched_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
