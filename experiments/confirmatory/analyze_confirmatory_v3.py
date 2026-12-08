"""Automated Zero-Cherry-Picking Confirmatory Analysis Pipeline v4.0 (EPISTEMIC-LOCKED-EVALUATION-004).

Ingests saved paired prediction archives (`pool_*/predictions.npz` + `pool_metadata.json`)
produced by `run_confirmatory_v3.py` and deterministically generates:
1. Primary Hypothesis Decision Table (P1-P6) with exact 8-test Holm-Bonferroni FWER control
   (covering P1, P3, P4, P5_sup, P5_ni, P5_inf, P6_excess, P6_ruled_out) plus co-primary
   intersection-union noninferiority gate P2 for H1:
   - R1 P5 four-way decision semantics:
       SUPERIORITY_ESTABLISHED | NONINFERIORITY_ESTABLISHED | INFERIORITY_ESTABLISHED | INCONCLUSIVE
   - R2 P6 three-way decision semantics:
       MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED | MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT | INCONCLUSIVE
     (strictly stating what N_train=20,000 establishes without causal scale-mitigation overclaims)
2. Exact Owen (2007) pool-stratified paired crossed world x seed bootstrap with Hall-Wilson
   null-centered p-values, explicitly separating unadjusted marginal 95% CIs from conservative
   simultaneous Bonferroni CIs and stating the finite P=3 source-pool caveat.
3. Strict undefined-statistic (NaN/Inf) and incomplete-run guards preventing invalid or partial
   runs from silently emitting confirmed/established verdicts.
4. Comprehensive H1, H2, H3 (all thresholds, denominators, matched-coverage risk, tail errors,
   temperature-scaling mitigation), secondary prespecified (S1-S4), and small-world accuracy-
   compute frontier + amortization break-even analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from epistemic.evaluation.metrics import (
    evaluate_predictions,
    excess_brier_decomposition,
    tail_risk_audit,
    wilson_binomial_ci,
)
from experiments.confirmatory.run_confirmatory_v3 import (
    DEFAULT_CONFIG_PATH,
    load_confirmatory_config,
)

# Exact 8-test primary Holm-Bonferroni family controlling FWER <= alpha across all confirmatory verdicts
HOLM_FAMILY_SIZE = 8


def _per_world_endpoint(
    endpoint: str,
    y_true: np.ndarray,
    preds_s_w: np.ndarray,
    p_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-world scalar loss/event array of shape (S, W) for a given endpoint.

    Preserves NaN/Inf values so downstream validity guards explicitly reject undefined statistics.
    """
    raw = preds_s_w.astype(np.float64)
    y = y_true.astype(np.float64)[None, :]
    if not (np.all(np.isfinite(raw)) and np.all(np.isfinite(y))):
        return np.full_like(raw, np.nan, dtype=np.float64)
    p = np.clip(raw, 1e-7, 1.0 - 1e-7)
    if endpoint == "brier":
        return (y - p) ** 2
    if endpoint == "nll":
        return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if endpoint == "kl_to_o2":
        if p_ref is None or not np.all(np.isfinite(p_ref)):
            return np.full_like(raw, np.nan, dtype=np.float64)
        pr = np.clip(p_ref.astype(np.float64), 1e-12, 1.0 - 1e-12)[None, :]
        return pr * np.log(pr / p) + (1.0 - pr) * np.log((1.0 - pr) / (1.0 - p))
    if endpoint == "unconditional_hc_error_090":
        conf = np.maximum(p, 1.0 - p)
        y_hat = (p >= 0.5).astype(np.float64)
        return ((conf >= 0.90) & (y_hat != y)).astype(np.float64)
    raise ValueError(f"Unsupported endpoint: {endpoint}")


def _null_centered_bootstrap_p(
    pooled_boot: np.ndarray,
    pooled_obs: float,
    *,
    direction: str,
    null_value: float,
) -> float:
    """Hall-Wilson null-centered one-sided bootstrap p-value with strict finiteness guard."""
    if not (np.isfinite(pooled_obs) and np.isfinite(null_value) and np.all(np.isfinite(pooled_boot))):
        return 1.0
    n_boot = int(pooled_boot.size)
    if n_boot < 1:
        return 1.0
    # Shift bootstrap distribution to the boundary of H0: T* = (boot - obs) + null_value
    null_boot = (pooled_boot - pooled_obs) + float(null_value)
    if direction in ("less_than", "noninferior_within_margin"):
        # Reject H0: diff >= null_value in favor of H1: diff < null_value
        return float((1 + int(np.sum(null_boot <= pooled_obs))) / (n_boot + 1))
    if direction == "greater_than":
        # Reject H0: diff <= null_value in favor of H1: diff > null_value
        return float((1 + int(np.sum(null_boot >= pooled_obs))) / (n_boot + 1))
    raise ValueError(f"Unknown direction: {direction}")


def _paired_crossed_bootstrap_distribution(
    diffs_by_pool: list[np.ndarray],
    *,
    n_boot: int,
    seed: int = 202603,
    bonferroni_family_size: int = HOLM_FAMILY_SIZE,
    alpha_fwer: float = 0.05,
) -> dict[str, Any]:
    """Pool-stratified Owen (2007) paired two-way crossed world x seed bootstrap.

    Uses exact algebraic multinomial weights:
        mean(D[ix_(s_idx, w_idx)]) == (n_s / S)^T @ D @ (n_w / W)
    preserving exact world-level pairing across comparators and exact seed-level variability.
    Rejects any non-finite input without silently producing small p-values.
    """
    n_pools = len(diffs_by_pool)
    if n_pools == 0 or any(d.size == 0 or not np.all(np.isfinite(d)) for d in diffs_by_pool):
        return {
            "valid_statistic": False,
            "pooled_mean_diff": float("nan"),
            "pooled_unadjusted_ci95": [float("nan"), float("nan")],
            "pooled_unadjusted_ci_label": "unadjusted_marginal_95pct_NOT_simultaneous",
            "simultaneous_bonferroni_ci": [float("nan"), float("nan")],
            "simultaneous_bonferroni_level": 1.0 - alpha_fwer / max(bonferroni_family_size, 1),
            "pooled_boot_se": float("nan"),
            "pooled_boot_draws": np.array([], dtype=np.float64),
            "n_pools": n_pools,
            "pool_level_std_across_pools": float("nan"),
            "per_pool": [],
            "finite_pool_caveat": "Invalid or undefined statistic encountered.",
        }

    rng = np.random.default_rng(seed)
    per_pool_stats: list[dict[str, Any]] = []
    boot_pool_means = np.empty((n_pools, n_boot), dtype=np.float64)

    for p_idx, d_mat in enumerate(diffs_by_pool):
        s_cnt, w_cnt = d_mat.shape
        seed_means = np.mean(d_mat, axis=1)
        obs_p = float(np.mean(seed_means))
        seed_sd = float(np.std(seed_means, ddof=1)) if s_cnt > 1 else 0.0

        # Exact multinomial weights matching Owen's two-way crossed resampling
        w_weights = rng.multinomial(w_cnt, np.full(w_cnt, 1.0 / w_cnt), size=n_boot).astype(np.float64) / float(w_cnt)
        # (B, W) @ (W, S) -> (B, S): world-resampled seed means for each bootstrap draw
        boot_seed_means = w_weights @ d_mat.T
        if s_cnt > 1:
            s_weights = rng.multinomial(s_cnt, np.full(s_cnt, 1.0 / s_cnt), size=n_boot).astype(np.float64) / float(s_cnt)
            b_draws = np.sum(boot_seed_means * s_weights, axis=1)
        else:
            b_draws = boot_seed_means[:, 0]

        boot_pool_means[p_idx] = b_draws
        per_pool_stats.append({
            "pool_idx": p_idx,
            "n_seeds": int(s_cnt),
            "n_worlds": int(w_cnt),
            "mean_diff": obs_p,
            "seed_diff_std": seed_sd,
            "per_seed_diffs": [float(x) for x in seed_means],
            "unadjusted_crossed_ci95": [float(np.percentile(b_draws, 2.5)), float(np.percentile(b_draws, 97.5))],
        })

    pooled_obs = float(np.mean([r["mean_diff"] for r in per_pool_stats]))
    pooled_boot = np.mean(boot_pool_means, axis=0)
    ci95 = [float(np.percentile(pooled_boot, 2.5)), float(np.percentile(pooled_boot, 97.5))]
    bonf_alpha = alpha_fwer / max(bonferroni_family_size, 1)
    bonf_q_lo = 100.0 * (bonf_alpha / 2.0)
    bonf_q_hi = 100.0 * (1.0 - bonf_alpha / 2.0)
    bonf_ci = [float(np.percentile(pooled_boot, bonf_q_lo)), float(np.percentile(pooled_boot, bonf_q_hi))]
    boot_se = float(np.std(pooled_boot, ddof=1))

    return {
        "valid_statistic": bool(np.isfinite(pooled_obs) and np.all(np.isfinite(pooled_boot))),
        "pooled_mean_diff": pooled_obs,
        "pooled_unadjusted_ci95": ci95,
        "pooled_unadjusted_ci_label": "unadjusted_marginal_95pct_NOT_simultaneous",
        "simultaneous_bonferroni_ci": bonf_ci,
        "simultaneous_bonferroni_level": round(1.0 - bonf_alpha, 6),
        "pooled_boot_se": boot_se,
        "pooled_boot_draws": pooled_boot,
        "n_pools": n_pools,
        "pool_level_std_across_pools": (
            float(np.std([r["mean_diff"] for r in per_pool_stats], ddof=1)) if n_pools > 1 else 0.0
        ),
        "finite_pool_caveat": (
            f"Bootstrap stratifies across the {n_pools} sampled source pools; with P={n_pools}, "
            "world x seed resampling quantifies evaluation-world and training-seed uncertainty "
            "conditional on these pools rather than asymptotic cross-population normal CIs."
        ),
        "per_pool": per_pool_stats,
    }


def _paired_crossed_test_pooled(
    diffs_by_pool: list[np.ndarray],
    *,
    direction: str,
    null_value: float,
    n_boot: int,
    seed: int = 202603,
    bonferroni_family_size: int = HOLM_FAMILY_SIZE,
    alpha_fwer: float = 0.05,
) -> dict[str, Any]:
    """Paired crossed bootstrap summary + Hall-Wilson null-centered p-values."""
    dist = _paired_crossed_bootstrap_distribution(
        diffs_by_pool,
        n_boot=n_boot,
        seed=seed,
        bonferroni_family_size=bonferroni_family_size,
        alpha_fwer=alpha_fwer,
    )
    boot = dist.pop("pooled_boot_draws")
    obs = dist["pooled_mean_diff"]
    if not dist["valid_statistic"]:
        p_val_null = 1.0
        p_val_zero = 1.0
    else:
        p_val_null = _null_centered_bootstrap_p(boot, obs, direction=direction, null_value=null_value)
        p_val_zero = _null_centered_bootstrap_p(boot, obs, direction=direction, null_value=0.0)
    dist.update({
        "pooled_crossed_ci95": dist["pooled_unadjusted_ci95"],
        "null_value": float(null_value),
        "p_value_vs_null": p_val_null,
        "p_value_vs_zero": p_val_zero,
    })
    return dist


def _holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values preserving monotonicity and NaN safety."""
    sanitized = {
        tid: (1.0 if not np.isfinite(p) else float(np.clip(p, 0.0, 1.0)))
        for tid, p in p_values.items()
    }
    items = sorted(sanitized.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (tid, p_raw) in enumerate(items):
        adj = min(1.0, (m - rank) * p_raw)
        running_max = max(running_max, adj)
        adjusted[tid] = running_max
    return adjusted


def _paired_threshold_crossing_audit(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    p_ref: np.ndarray,
    threshold: float = 0.90,
) -> dict[str, Any]:
    """Compute exact per-world paired threshold-crossing events, counts, RD, RR, and McNemar p-value."""
    s_max = max(preds_a.shape[0], preds_b.shape[0])
    a = np.broadcast_to(preds_a, (s_max, y_true.size))
    b = np.broadcast_to(preds_b, (s_max, y_true.size))
    y = y_true.astype(np.int8)[None, :]
    ref = p_ref[None, :]

    conf_a = np.maximum(a, 1.0 - a)
    conf_b = np.maximum(b, 1.0 - b)
    conf_ref = np.maximum(ref, 1.0 - ref)

    exc_a = conf_a >= threshold
    exc_b = conf_b >= threshold
    exc_ref = conf_ref >= threshold

    inc_a = (a >= 0.5).astype(np.int8) != y
    inc_b = (b >= 0.5).astype(np.int8) != y
    inc_ref = (ref >= 0.5).astype(np.int8) != y

    hc_err_a = exc_a & inc_a
    hc_err_b = exc_b & inc_b
    hc_err_ref = exc_ref & inc_ref
    disagree_a_ref = exc_a != exc_ref
    disagree_b_ref = exc_b != exc_ref

    n10_per_seed = np.sum(hc_err_a & (~hc_err_b), axis=1)
    n01_per_seed = np.sum((~hc_err_a) & hc_err_b, axis=1)
    mcnemar_p_per_seed = [
        float(binomtest(int(n10), int(n10 + n01), 0.5).pvalue) if int(n10 + n01) > 0 else 1.0
        for n10, n01 in zip(n10_per_seed, n01_per_seed, strict=True)
    ]

    a_err_counts = np.sum(hc_err_a, axis=1)
    a_cov_counts = np.sum(exc_a, axis=1)
    b_err_counts = np.sum(hc_err_b, axis=1)
    b_cov_counts = np.sum(exc_b, axis=1)
    ref_err_count = int(np.sum(hc_err_ref[0]))
    ref_cov_count = int(np.sum(exc_ref[0]))

    rate_a = float(np.mean(hc_err_a))
    rate_b = float(np.mean(hc_err_b))
    rd = rate_a - rate_b
    rr = rate_a / rate_b if rate_b > 0.0 else float("inf") if rate_a > 0.0 else 1.0

    cond_a_seeds = [
        float(e / c) if c > 0 else float("nan")
        for e, c in zip(a_err_counts, a_cov_counts, strict=True)
    ]
    cond_b_seeds = [
        float(e / c) if c > 0 else float("nan")
        for e, c in zip(b_err_counts, b_cov_counts, strict=True)
    ]

    # Multi-seed mean matched-coverage risk and local posterior error diagnostics
    ta_a_all = [tail_risk_audit(y_true, a[s_i], p_ref=p_ref) for s_i in range(s_max)]
    ta_b_all = [tail_risk_audit(y_true, b[s_i], p_ref=p_ref) for s_i in range(s_max)]
    key_t = f"{threshold:.2f}"

    def _mean_matched_cov(ta_list: list[dict[str, Any]]) -> dict[str, float]:
        out_mc: dict[str, float] = {}
        for ck in ("0.20", "0.40", "0.60", "0.80"):
            vals = [t["by_matched_coverage"][ck]["risk"] for t in ta_list]
            out_mc[ck] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
        return out_mc

    def _mean_local_err(ta_list: list[dict[str, Any]]) -> dict[str, float]:
        keys = ("mean_abs_err", "p95_abs_err", "p99_abs_err", "max_abs_err")
        return {k: float(np.mean([t["local_posterior_error"][k] for t in ta_list])) for k in keys}

    return {
        "threshold": threshold,
        "n_worlds": int(y_true.size),
        "n_seeds_compared": int(s_max),
        "model_a_uncond_hc_error_rate": rate_a,
        "model_b_uncond_hc_error_rate": rate_b,
        "oracle_uncond_hc_error_rate": float(ref_err_count / max(y_true.size, 1)),
        "model_a_cond_hc_error_rate_mean": (
            float(np.nanmean(cond_a_seeds)) if not np.all(np.isnan(cond_a_seeds)) else float("nan")
        ),
        "model_b_cond_hc_error_rate_mean": (
            float(np.nanmean(cond_b_seeds)) if not np.all(np.isnan(cond_b_seeds)) else float("nan")
        ),
        "oracle_cond_hc_error_rate": float(ref_err_count / ref_cov_count) if ref_cov_count > 0 else float("nan"),
        "model_a_mean_hc_error_count": float(np.mean(a_err_counts)),
        "model_a_mean_hc_pred_count": float(np.mean(a_cov_counts)),
        "model_b_mean_hc_error_count": float(np.mean(b_err_counts)),
        "model_b_mean_hc_pred_count": float(np.mean(b_cov_counts)),
        "oracle_hc_error_count": ref_err_count,
        "oracle_hc_pred_count": ref_cov_count,
        "paired_risk_difference_a_minus_b": rd,
        "relative_risk_a_over_b": rr,
        "model_a_coverage": float(np.mean(exc_a)),
        "model_b_coverage": float(np.mean(exc_b)),
        "oracle_coverage": float(np.mean(exc_ref)),
        "model_a_oracle_threshold_disagreement_rate": float(np.mean(disagree_a_ref)),
        "model_b_oracle_threshold_disagreement_rate": float(np.mean(disagree_b_ref)),
        "discordant_a_only_errors_mean": float(np.mean(n10_per_seed)),
        "discordant_b_only_errors_mean": float(np.mean(n01_per_seed)),
        "mcnemar_exact_p_per_seed": mcnemar_p_per_seed,
        "mcnemar_median_p": float(np.median(mcnemar_p_per_seed)),
        "model_a_matched_coverage_risk_mean": _mean_matched_cov(ta_a_all),
        "model_b_matched_coverage_risk_mean": _mean_matched_cov(ta_b_all),
        "model_a_local_err_mean": _mean_local_err(ta_a_all),
        "model_b_local_err_mean": _mean_local_err(ta_b_all),
        "seed0_model_a_tail": ta_a_all[0]["by_threshold"].get(key_t, {}),
        "seed0_model_b_tail": ta_b_all[0]["by_threshold"].get(key_t, {}),
        "seed0_model_a_uncond_wilson95": list(wilson_binomial_ci(int(a_err_counts[0]), int(y_true.size))),
        "seed0_model_b_uncond_wilson95": list(wilson_binomial_ci(int(b_err_counts[0]), int(y_true.size))),
    }


def _check_run_completeness(
    run_manifest: dict[str, Any],
    pools_data: list[tuple[dict[str, Any], dict[str, np.ndarray]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Validate that locked confirmatory runs have all required pools, seeds, worlds, and completed status."""
    mode = str(run_manifest.get("mode", "unknown"))
    issues: list[str] = []
    if mode == "locked-confirmatory":
        req_pools = int(cfg["confirmatory"]["n_pools"])
        req_seeds = len(cfg["confirmatory"]["seeds"])
        req_eval = int(cfg["confirmatory"]["n_eval"])
        req_train = int(cfg["confirmatory"]["n_train"])
        if len(pools_data) != req_pools:
            issues.append(f"Expected {req_pools} completed pools, found {len(pools_data)}.")
        for idx, (meta, npz) in enumerate(pools_data):
            if meta.get("status", "completed") != "completed":
                issues.append(f"Pool {idx} status is '{meta.get('status')}', not 'completed'.")
            if len(meta.get("seeds", [])) != req_seeds:
                issues.append(f"Pool {idx} has {len(meta.get('seeds', []))} seeds, expected {req_seeds}.")
            if int(meta.get("n_eval", 0)) != req_eval:
                issues.append(f"Pool {idx} has n_eval={meta.get('n_eval')}, expected {req_eval}.")
            if int(meta.get("n_train", 0)) != req_train:
                issues.append(f"Pool {idx} has n_train={meta.get('n_train')}, expected {req_train}.")
            for k, arr in npz.items():
                if not np.all(np.isfinite(arr)):
                    issues.append(f"Pool {idx} array '{k}' contains non-finite (NaN/Inf) entries.")
    else:
        for idx, (_, npz) in enumerate(pools_data):
            for k, arr in npz.items():
                if not np.all(np.isfinite(arr)):
                    issues.append(f"Pool {idx} array '{k}' contains non-finite (NaN/Inf) entries.")
    return {
        "complete": len(issues) == 0,
        "mode": mode,
        "issues": issues,
    }


def _summarize_split_models(
    pools_data: list[tuple[dict[str, Any], dict[str, np.ndarray]]],
    split_name: str,
    ref_key: str | None = "O2_single_world",
) -> dict[str, dict[str, Any]]:
    """Aggregate standard metrics (Brier, NLL, KL, HCER@0.90, coverage) for every saved model on a split."""
    prefix = f"{split_name}__"
    ignore = {"world_ids", "y_true"}
    model_names = sorted({
        k[len(prefix) :]
        for _, npz in pools_data
        for k in npz
        if k.startswith(prefix) and k[len(prefix) :] not in ignore
    })
    out: dict[str, dict[str, Any]] = {}
    for mname in model_names:
        briers, nlls, kls, uhcers, chcers, covs = [], [], [], [], [], []
        per_pool_brier: list[float] = []
        per_pool_nll: list[float] = []
        for _, npz in pools_data:
            key = f"{prefix}{mname}"
            if key not in npz:
                continue
            y = npz[f"{prefix}y_true"]
            p_ref = npz[f"{prefix}{ref_key}"][0] if (ref_key and f"{prefix}{ref_key}" in npz) else None
            arr = npz[key]
            pb_list, pn_list = [], []
            for s_i in range(arr.shape[0]):
                ev = evaluate_predictions(y, arr[s_i], p_oracle_info_matched=p_ref)
                briers.append(ev["brier"])
                nlls.append(ev["nll"])
                pb_list.append(ev["brier"])
                pn_list.append(ev["nll"])
                if "kl_to_info_matched" in ev:
                    kls.append(ev["kl_to_info_matched"])
                conf = np.maximum(arr[s_i], 1.0 - arr[s_i])
                exc = conf >= 0.90
                err = ((arr[s_i] >= 0.5).astype(np.int8) != y.astype(np.int8))
                uhcers.append(float(np.mean(exc & err)))
                covs.append(float(np.mean(exc)))
                chcers.append(float(np.sum(exc & err) / np.sum(exc)) if np.any(exc) else float("nan"))
            per_pool_brier.append(float(np.mean(pb_list)))
            per_pool_nll.append(float(np.mean(pn_list)))
        if briers:
            out[mname] = {
                "n_seed_pool_evals": len(briers),
                "brier_mean": float(np.mean(briers)),
                "brier_std": float(np.std(briers, ddof=1)) if len(briers) > 1 else 0.0,
                "nll_mean": float(np.mean(nlls)),
                "nll_std": float(np.std(nlls, ddof=1)) if len(nlls) > 1 else 0.0,
                "kl_to_ref_mean": float(np.mean(kls)) if kls else None,
                "kl_to_ref_std": float(np.std(kls, ddof=1)) if len(kls) > 1 else 0.0 if kls else None,
                "uncond_hcer_090_mean": float(np.mean(uhcers)),
                "cond_hcer_090_mean": float(np.nanmean(chcers)) if not np.all(np.isnan(chcers)) else float("nan"),
                "coverage_090_mean": float(np.mean(covs)),
                "per_pool_brier_mean": per_pool_brier,
                "per_pool_nll_mean": per_pool_nll,
            }
    return out


def analyze_confirmatory_run(
    run_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    n_boot_override: int | None = None,
) -> dict[str, Any]:
    """Execute full automated confirmatory analysis on a completed run directory."""
    cfg, cfg_sha = load_confirmatory_config(config_path)
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    pool_dirs = sorted(run_dir.glob("pool_*"))
    if not pool_dirs:
        raise FileNotFoundError(f"No pool_* directories found in {run_dir}")

    is_smoke = run_manifest.get("mode") == "dev-smoke"
    n_boot = (
        n_boot_override
        if n_boot_override is not None
        else int(cfg["dev_smoke"]["bootstrap_resamples"] if is_smoke else cfg["confirmatory"]["bootstrap_resamples"])
    )
    alpha_fwer = float(cfg["statistical_protocol"]["family_wise_alpha"])

    pools_data: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
    for pdir in pool_dirs:
        meta = json.loads((pdir / "pool_metadata.json").read_text(encoding="utf-8"))
        npz = dict(np.load(pdir / "predictions.npz"))
        pools_data.append((meta, npz))

    completeness = _check_run_completeness(run_manifest, pools_data, cfg)

    # 1. Primary Hypothesis Ledger Evaluation (P1-P6) with exact 8-test Holm-Bonferroni family + P2 IU gate
    ledger_specs = cfg["statistical_protocol"]["primary_hypothesis_ledger"]
    raw_primary_results: dict[str, dict[str, Any]] = {}
    holm_raw_p_family: dict[str, float] = {}

    for idx_spec, spec in enumerate(ledger_specs):
        tid = spec["test_id"]
        sp = spec["split"]
        ma = spec["model_a"]
        mb = spec["model_b"]
        ep = spec["endpoint"]
        direction = spec["direction"]
        mme = spec["min_meaningful_effect"]
        ni_margin = spec["noninferiority_margin"]

        diffs_by_pool: list[np.ndarray] = []
        missing_key = False
        for _, npz in pools_data:
            if f"{sp}__y_true" not in npz or f"{sp}__{ma}" not in npz or f"{sp}__{mb}" not in npz:
                missing_key = True
                break
            y = npz[f"{sp}__y_true"]
            pa = npz[f"{sp}__{ma}"]
            pb = npz[f"{sp}__{mb}"]
            pref = npz[f"{sp}__O2_single_world"][0] if f"{sp}__O2_single_world" in npz else None
            la = _per_world_endpoint(ep, y, pa, pref)
            lb = _per_world_endpoint(ep, y, pb, pref)
            s_max = max(la.shape[0], lb.shape[0])
            diffs_by_pool.append(np.broadcast_to(la, (s_max, y.size)) - np.broadcast_to(lb, (s_max, y.size)))

        if missing_key:
            diffs_by_pool = [np.array([[np.nan]], dtype=np.float64)]

        dist = _paired_crossed_bootstrap_distribution(
            diffs_by_pool,
            n_boot=n_boot,
            seed=202600 + idx_spec,
            bonferroni_family_size=HOLM_FAMILY_SIZE,
            alpha_fwer=alpha_fwer,
        )
        boot = dist.pop("pooled_boot_draws")
        obs = dist["pooled_mean_diff"]
        valid = bool(dist["valid_statistic"])

        # Compute exact null-centered bootstrap p-values for every declared hypothesis boundary
        subtests: dict[str, dict[str, Any]] = {}
        if tid == "P2":
            margin = float(ni_margin)
            p_ni = _null_centered_bootstrap_p(boot, obs, direction="noninferior_within_margin", null_value=margin) if valid else 1.0
            subtests["P2_ni"] = {"null_value": margin, "direction": "less_than", "p_raw": p_ni}
            primary_null = margin
            primary_p = p_ni
            p_zero = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=0.0) if valid else 1.0
        elif tid == "P5":
            m_sup = float(mme)
            m_ni = float(ni_margin)
            p_sup = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=m_sup) if valid else 1.0
            p_ni = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=m_ni) if valid else 1.0
            p_inf = _null_centered_bootstrap_p(boot, obs, direction="greater_than", null_value=m_ni) if valid else 1.0
            p_zero = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=0.0) if valid else 1.0
            subtests["P5_sup"] = {"null_value": m_sup, "direction": "less_than", "p_raw": p_sup}
            subtests["P5_ni"] = {"null_value": m_ni, "direction": "less_than", "p_raw": p_ni}
            subtests["P5_inf"] = {"null_value": m_ni, "direction": "greater_than", "p_raw": p_inf}
            holm_raw_p_family["P5_sup"] = p_sup
            holm_raw_p_family["P5_ni"] = p_ni
            holm_raw_p_family["P5_inf"] = p_inf
            primary_null = m_sup
            primary_p = p_sup
        elif tid == "P6":
            m_exc = float(mme)
            p_exc = _null_centered_bootstrap_p(boot, obs, direction="greater_than", null_value=m_exc) if valid else 1.0
            p_out = _null_centered_bootstrap_p(boot, obs, direction="less_than", null_value=m_exc) if valid else 1.0
            p_zero = _null_centered_bootstrap_p(boot, obs, direction="greater_than", null_value=0.0) if valid else 1.0
            subtests["P6_excess"] = {"null_value": m_exc, "direction": "greater_than", "p_raw": p_exc}
            subtests["P6_ruled_out"] = {"null_value": m_exc, "direction": "less_than", "p_raw": p_out}
            holm_raw_p_family["P6_excess"] = p_exc
            holm_raw_p_family["P6_ruled_out"] = p_out
            primary_null = m_exc
            primary_p = p_exc
        else:
            m_val = float(mme) if mme is not None else 0.0
            p_sup = _null_centered_bootstrap_p(boot, obs, direction=direction, null_value=m_val) if valid else 1.0
            p_zero = _null_centered_bootstrap_p(boot, obs, direction=direction, null_value=0.0) if valid else 1.0
            subtests[tid] = {"null_value": m_val, "direction": direction, "p_raw": p_sup}
            if bool(spec["in_holm_family"]):
                holm_raw_p_family[tid] = p_sup
            primary_null = m_val
            primary_p = p_sup

        res: dict[str, Any] = {
            **dist,
            "pooled_crossed_ci95": dist["pooled_unadjusted_ci95"],
            "null_value": primary_null,
            "p_value_vs_null": primary_p,
            "p_value_vs_zero": p_zero,
            "subtests": subtests,
            "test_id": tid,
            "hypothesis": spec["hypothesis"],
            "test_type": spec["test_type"],
            "in_holm_family": bool(spec["in_holm_family"]),
            "model_a": ma,
            "model_b": mb,
            "split": sp,
            "endpoint": ep,
            "direction": direction,
            "min_meaningful_effect": mme,
            "noninferiority_margin": ni_margin,
            "description": spec["description"],
        }
        if ep == "unconditional_hc_error_090" and not missing_key:
            res["paired_threshold_audit_by_pool"] = [
                _paired_threshold_crossing_audit(
                    npz[f"{sp}__y_true"],
                    npz[f"{sp}__{ma}"],
                    npz[f"{sp}__{mb}"],
                    npz[f"{sp}__O2_single_world"][0],
                    threshold=0.90,
                )
                for _, npz in pools_data
            ]

        raw_primary_results[tid] = res

    # Exact 8-test Holm-Bonferroni adjustment across all confirmatory family claims
    adj_holm = _holm_bonferroni_adjust(holm_raw_p_family)

    decision_table: list[dict[str, Any]] = []
    for spec in ledger_specs:
        tid = spec["test_id"]
        r = raw_primary_results[tid]
        for sub_id, sub in r["subtests"].items():
            sub["p_holm"] = adj_holm.get(sub_id)

        if tid == "P5":
            r["holm_adjusted_p_vs_null"] = adj_holm.get("P5_sup")
            r["holm_adjusted_p_noninferiority"] = adj_holm.get("P5_ni")
            r["holm_adjusted_p_inferiority"] = adj_holm.get("P5_inf")
        elif tid == "P6":
            r["holm_adjusted_p_vs_null"] = adj_holm.get("P6_excess")
            r["holm_adjusted_p_ruled_out"] = adj_holm.get("P6_ruled_out")
        else:
            r["holm_adjusted_p_vs_null"] = adj_holm.get(tid)

        ci_lo, ci_hi = r["pooled_unadjusted_ci95"]
        obs_val = r["pooled_mean_diff"]
        valid = bool(r["valid_statistic"])

        if not completeness["complete"]:
            passed = False
            verdict = "BLOCKED_INCOMPLETE_RUN"
        elif not valid:
            passed = False
            verdict = "INVALID_UNDEFINED_STATISTIC"
        elif tid == "P2":
            # Co-primary intersection-union noninferiority gate (one-sided alpha = 0.025, matching 95% CI upper bound)
            p_ni = float(r["subtests"]["P2_ni"]["p_raw"])
            passed = (p_ni < 0.025) and (ci_hi < float(spec["noninferiority_margin"]))
            verdict = "NONINFERIORITY_ESTABLISHED" if passed else "NONINFERIORITY_NOT_ESTABLISHED"
        elif tid == "P5":
            # R1 exact four-way statistical decision semantics under 8-test Holm-Bonferroni FWER control
            p_sup_adj = float(adj_holm["P5_sup"])
            p_ni_adj = float(adj_holm["P5_ni"])
            p_inf_adj = float(adj_holm["P5_inf"])
            m_sup = float(spec["min_meaningful_effect"])
            m_ni = float(spec["noninferiority_margin"])
            if (p_sup_adj < alpha_fwer) and (obs_val < m_sup):
                verdict = "SUPERIORITY_ESTABLISHED"
                passed = True
            elif (p_ni_adj < alpha_fwer) and (obs_val < m_ni):
                verdict = "NONINFERIORITY_ESTABLISHED"
                passed = False
            elif (p_inf_adj < alpha_fwer) and (obs_val > m_ni):
                verdict = "INFERIORITY_ESTABLISHED"
                passed = False
            else:
                verdict = "INCONCLUSIVE"
                passed = False
        elif tid == "P6":
            # R2 exact three-way decision semantics (no causal scale-mitigation overclaim!)
            p_exc_adj = float(adj_holm["P6_excess"])
            p_out_adj = float(adj_holm["P6_ruled_out"])
            m_exc = float(spec["min_meaningful_effect"])
            if (p_exc_adj < alpha_fwer) and (obs_val > m_exc):
                verdict = "MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED"
                passed = True
            elif (p_out_adj < alpha_fwer) and (obs_val < m_exc):
                verdict = "MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT"
                passed = False
                r["scale_interpretation_caveat"] = (
                    "This result establishes only that meaningful excess unconditional high-confidence error "
                    "above +0.010 is ruled out at N_train=20,000; it does NOT constitute a causal proof of "
                    "mitigation by training scale without a controlled cross-size experiment."
                )
            else:
                verdict = "INCONCLUSIVE"
                passed = False
        elif spec["direction"] == "less_than":
            p_adj = float(adj_holm[tid])
            passed = (p_adj < alpha_fwer) and (obs_val < float(spec["min_meaningful_effect"]))
            verdict = "SUPERIORITY_ESTABLISHED" if passed else "NOT_CONFIRMED"
        else:
            p_adj = float(adj_holm[tid])
            passed = (p_adj < alpha_fwer) and (obs_val > float(spec["min_meaningful_effect"]))
            verdict = "EFFECT_ESTABLISHED" if passed else "NOT_CONFIRMED"

        r["passed"] = bool(passed)
        r["verdict"] = verdict
        decision_table.append(r)

    if not completeness["complete"]:
        hypothesis_verdicts = {
            "H1": "BLOCKED_INCOMPLETE_RUN",
            "H2_vs_brittle_and_naive_B5": "BLOCKED_INCOMPLETE_RUN",
            "H2_vs_fallback_hybrid": "BLOCKED_INCOMPLETE_RUN",
            "H3": "BLOCKED_INCOMPLETE_RUN",
        }
    else:
        p1_res = raw_primary_results["P1"]
        p2_res = raw_primary_results["P2"]
        hypothesis_verdicts = {
            "H1": "CONFIRMED" if (p1_res["passed"] and p2_res["passed"]) else "NOT_CONFIRMED",
            "H2_vs_brittle_and_naive_B5": (
                "CONFIRMED"
                if (raw_primary_results["P3"]["passed"] and raw_primary_results["P4"]["passed"])
                else "NOT_CONFIRMED"
            ),
            "H2_vs_fallback_hybrid": raw_primary_results["P5"]["verdict"],
            "H3": raw_primary_results["P6"]["verdict"],
        }

    # 2. Secondary Prespecified Tests (S1-S6 from frozen config)
    secondary_specs = list(cfg["statistical_protocol"]["secondary_prespecified_tests"])

    secondary_results: list[dict[str, Any]] = []
    for spec in secondary_specs:
        sp = spec["split"]
        ma = spec["model_a"]
        mb = spec["model_b"]
        ep = spec["endpoint"]
        diffs_by_pool = []
        missing = False
        for _, npz in pools_data:
            if f"{sp}__y_true" not in npz or f"{sp}__{ma}" not in npz or f"{sp}__{mb}" not in npz:
                missing = True
                break
            y = npz[f"{sp}__y_true"]
            pa = npz[f"{sp}__{ma}"]
            pb = npz[f"{sp}__{mb}"]
            pref = npz[f"{sp}__O2_single_world"][0] if f"{sp}__O2_single_world" in npz else None
            la = _per_world_endpoint(ep, y, pa, pref)
            lb = _per_world_endpoint(ep, y, pb, pref)
            s_max = max(la.shape[0], lb.shape[0])
            diffs_by_pool.append(np.broadcast_to(la, (s_max, y.size)) - np.broadcast_to(lb, (s_max, y.size)))
        if missing:
            continue
        sec_r = _paired_crossed_test_pooled(
            diffs_by_pool, direction="less_than", null_value=0.0, n_boot=n_boot, seed=30300 + len(secondary_results)
        )
        # Provide transparent qualitative interpretation for S1 temperature scaling
        ci_lo_s, ci_hi_s = sec_r["pooled_unadjusted_ci95"]
        if spec["test_id"] == "S1":
            if not sec_r["valid_statistic"]:
                sec_r["mitigation_interpretation"] = "INVALID_UNDEFINED_STATISTIC"
            elif ci_hi_s < 0.0:
                sec_r["mitigation_interpretation"] = "REDUCED_UNCOND_HC_ERRORS_UNADJUSTED_CI_BELOW_ZERO"
            elif ci_lo_s > 0.0:
                sec_r["mitigation_interpretation"] = "INCREASED_UNCOND_HC_ERRORS_UNADJUSTED_CI_ABOVE_ZERO"
            else:
                sec_r["mitigation_interpretation"] = "INCONCLUSIVE_UNADJUSTED_CI_INCLUDES_ZERO"
        sec_r.update({
            "test_id": spec["test_id"],
            "hypothesis": spec["hypothesis"],
            "status_label": "SECONDARY_PRESPECIFIED_UNADJUSTED",
            "model_a": ma,
            "model_b": mb,
            "split": sp,
            "endpoint": ep,
            "description": spec["description"],
        })
        secondary_results.append(sec_r)

    # 3. Comprehensive H1, H2, and H3 Multi-Model / Multi-Threshold Summaries
    h1_summary = {
        sp: _summarize_split_models(pools_data, sp, ref_key="O2_single_world")
        for sp in ("e1_test_id_seen", "e1_test_ood_unseen", "e1_test_shift_silent", "e1_test_shift_recent_m8")
    }
    h2_summary = {
        sp: _summarize_split_models(pools_data, sp, ref_key="O2_single_world")
        for sp in (
            "e2_test_id_vis100",
            "e2_test_ood_partial50",
            "e2_test_ood_hidden00",
            "e2_test_ood_mnar",
            "e2_test_ood_misattr20",
        )
    }

    h3_summary: dict[str, Any] = {}
    for sp in ("e2_test_ood_noisy_c080_k16", "e2_test_ood_exact_c100_k16"):
        h3_summary[sp] = {
            "all_models_overview": _summarize_split_models(pools_data, sp, ref_key="O2_single_world"),
            "paired_m2_vs_b5_by_threshold": {},
            "paired_m2temp_vs_m2_tau90": [],
        }
        for tau in (0.70, 0.80, 0.90, 0.95, 0.99):
            key_tau = f"{tau:.2f}"
            h3_summary[sp]["paired_m2_vs_b5_by_threshold"][key_tau] = [
                _paired_threshold_crossing_audit(
                    npz[f"{sp}__y_true"],
                    npz[f"{sp}__M2_cluster_aware"],
                    npz[f"{sp}__B5_classical_cluster_bayes"],
                    npz[f"{sp}__O2_single_world"][0],
                    threshold=tau,
                )
                for _, npz in pools_data
                if f"{sp}__M2_cluster_aware" in npz and f"{sp}__B5_classical_cluster_bayes" in npz
            ]
        h3_summary[sp]["paired_m2temp_vs_m2_tau90"] = [
            _paired_threshold_crossing_audit(
                npz[f"{sp}__y_true"],
                npz[f"{sp}__M2_temp_scaled"],
                npz[f"{sp}__M2_cluster_aware"],
                npz[f"{sp}__O2_single_world"][0],
                threshold=0.90,
            )
            for _, npz in pools_data
            if f"{sp}__M2_temp_scaled" in npz and f"{sp}__M2_cluster_aware" in npz
        ]

    # 4. Small-World Exact vs. Classical IS vs. Single Neural vs. Ensemble Frontier & Amortization Break-Even
    small_cost_table: dict[str, dict[str, Any]] = {}
    amortization_breakeven: dict[str, dict[str, Any]] = {}
    n_small_worlds = int(pools_data[0][0]["n_small"])
    n_is = int(cfg["e2_worlds"]["approx_is_samples"])
    ens_k = len(pools_data[0][0]["ensemble_seeds"])

    for sw_split in ("small_vis100", "small_vis50", "small_vis00"):
        sw_models = [
            "O4_latent_partition_exact",
            "B5_classical_cluster_bayes",
            f"B5_approx_partition_is{n_is}",
            "M2_mixed_provenance",
            f"M2_mixed_provenance_ens{ens_k}",
        ]
        small_cost_table[sw_split] = {}
        for mname in sw_models:
            kls, ebs, briers, nlls, fits, infs, parts, ess_vals = [], [], [], [], [], [], [], []
            params, ens_sz, neural, rss = 0, 1, False, 0.0
            for meta, npz in pools_data:
                key = f"{sw_split}__{mname}"
                if key not in npz:
                    continue
                y = npz[f"{sw_split}__y_true"]
                p_ex = npz[f"{sw_split}__O4_latent_partition_exact"][0]
                arr = npz[key]
                for s_i in range(arr.shape[0]):
                    ev = evaluate_predictions(y, arr[s_i], p_oracle_info_matched=p_ex)
                    eb = excess_brier_decomposition(y, arr[s_i], p_ex)
                    kls.append(ev["kl_to_info_matched"])
                    ebs.append(eb["expected_excess_brier"])
                    briers.append(ev["brier"])
                    nlls.append(ev["nll"])
                cost = meta["model_costs"].get(f"SMALL::{sw_split}::{mname}", {})
                fits.append(float(cost.get("fit_seconds", 0.0)))
                infs.append(float(cost.get("inference_seconds", 0.0)))
                parts.append(float(cost.get("mean_partitions_evaluated", 1.0)))
                if "mean_ess" in cost and cost["mean_ess"] is not None:
                    ess_vals.append(float(cost["mean_ess"]))
                params = int(cost.get("parameters", 0))
                ens_sz = int(cost.get("ensemble_size", 1))
                neural = bool(cost.get("contains_neural_component", False))
                rss = max(rss, float(cost.get("peak_rss_mb", 0.0)))
            if kls:
                mean_inf_s = float(np.mean(infs))
                small_cost_table[sw_split][mname] = {
                    "contains_neural_component": neural,
                    "parameters": params,
                    "ensemble_size": ens_sz,
                    "kl_to_o4_latent_mean": float(np.mean(kls)),
                    "excess_brier_o4_mean": float(np.mean(ebs)),
                    "brier_mean": float(np.mean(briers)),
                    "nll_mean": float(np.mean(nlls)),
                    "mean_partitions_evaluated": float(np.mean(parts)),
                    "mean_ess": float(np.mean(ess_vals)) if ess_vals else None,
                    "mean_fit_seconds": float(np.mean(fits)),
                    "mean_inference_seconds": mean_inf_s,
                    "latency_ms_per_query": 1000.0 * mean_inf_s / max(n_small_worlds, 1),
                    "peak_rss_mb": rss,
                }

        # Compute amortization break-even N_be = C_train / (C_classical - C_neural) strictly when meaningful
        be_split: dict[str, Any] = {}
        for ref_cls in ("O4_latent_partition_exact", f"B5_approx_partition_is{n_is}"):
            for neu_name in ("M2_mixed_provenance", f"M2_mixed_provenance_ens{ens_k}"):
                if ref_cls not in small_cost_table[sw_split] or neu_name not in small_cost_table[sw_split]:
                    continue
                rc = small_cost_table[sw_split][ref_cls]
                nc = small_cost_table[sw_split][neu_name]
                c_cls = rc["mean_inference_seconds"] / max(n_small_worlds, 1)
                c_neu = nc["mean_inference_seconds"] / max(n_small_worlds, 1)
                c_train = nc["mean_fit_seconds"] - rc["mean_fit_seconds"]
                kl_gap = nc["kl_to_o4_latent_mean"] - rc["kl_to_o4_latent_mean"]
                comparable_accuracy = abs(kl_gap) <= 0.02  # within 0.02 nats of reference
                key_be = f"{neu_name}_vs_{ref_cls}"
                if c_cls <= c_neu:
                    be_split[key_be] = {
                        "meaningful_breakeven": False,
                        "n_breakeven_queries": None,
                        "reason": "Neural per-query inference cost is NOT lower than classical inference cost.",
                        "c_classical_ms": 1000.0 * c_cls,
                        "c_neural_ms": 1000.0 * c_neu,
                        "kl_gap_neural_minus_ref": kl_gap,
                    }
                elif not comparable_accuracy:
                    raw_be = max(c_train, 0.0) / (c_cls - c_neu)
                    be_split[key_be] = {
                        "meaningful_breakeven": False,
                        "n_breakeven_queries": None,
                        "raw_speed_only_breakeven_queries": raw_be,
                        "reason": (
                            f"Neural method does NOT meet comparable accuracy requirement "
                            f"(KL gap = {kl_gap:+.4f} nats > 0.02 nats threshold)."
                        ),
                        "c_classical_ms": 1000.0 * c_cls,
                        "c_neural_ms": 1000.0 * c_neu,
                        "kl_gap_neural_minus_ref": kl_gap,
                    }
                else:
                    be_split[key_be] = {
                        "meaningful_breakeven": True,
                        "n_breakeven_queries": max(c_train, 0.0) / (c_cls - c_neu),
                        "c_train_delta_seconds": c_train,
                        "c_classical_ms": 1000.0 * c_cls,
                        "c_neural_ms": 1000.0 * c_neu,
                        "kl_gap_neural_minus_ref": kl_gap,
                    }
        amortization_breakeven[sw_split] = be_split

    report = {
        "analysis_version": "4.0",
        "run_manifest": run_manifest,
        "run_completeness": completeness,
        "config_sha256": cfg_sha,
        "n_pools_analyzed": len(pools_data),
        "bootstrap_resamples": n_boot,
        "family_wise_alpha": alpha_fwer,
        "holm_family_size": HOLM_FAMILY_SIZE,
        "holm_family_tests": sorted(holm_raw_p_family.keys()),
        "hypothesis_verdicts": hypothesis_verdicts,
        "primary_decision_table": decision_table,
        "secondary_prespecified_results": secondary_results,
        "h1_all_models_summary": h1_summary,
        "h2_all_models_summary": h2_summary,
        "h3_tail_reliability_summary": h3_summary,
        "small_world_computational_cost_table": small_cost_table,
        "amortization_breakeven_analysis": amortization_breakeven,
    }

    (run_dir / "confirmatory_analysis_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Render zero-spin Markdown decision table
    lines = [
        f"# Automated Confirmatory Analysis Decision Report — `{run_manifest['experiment_id']}`",
        "",
        f"> **Epistemic Status:** `{run_manifest['epistemic_label']}`  ",
        f"> **Run Completeness:** `{completeness['complete']}` | **Pools:** {len(pools_data)} | "
        f"**Bootstrap:** {n_boot} | **Holm FWER:** {alpha_fwer} (`m = {HOLM_FAMILY_SIZE}` tests + `P2` IU gate)  ",
        "> **Interval Note:** Reported 95% CIs are **unadjusted marginal** crossed world × seed intervals (NOT simultaneous multiplicity-adjusted); decisions use exact Holm-adjusted null-centered bootstrap p-values.",
        "",
        "## Primary Hypothesis Decision Table (`P1`–`P6`)",
        "",
        "| Test | Hyp | Comparison (`A - B`) | Split | Endpoint | Pooled Diff [Unadj 95% CI] | Raw p | Holm p (m=8) | Verdict |",
        "| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in decision_table:
        ci = r["pooled_unadjusted_ci95"]
        p_raw = f"{r['p_value_vs_null']:.4f}" if np.isfinite(r["p_value_vs_null"]) else "NaN"
        hp = (
            f"{r['holm_adjusted_p_vs_null']:.4f}"
            if (r["holm_adjusted_p_vs_null"] is not None and np.isfinite(r["holm_adjusted_p_vs_null"]))
            else "IU Gate"
        )
        lines.append(
            f"| {r['test_id']} | {r['hypothesis']} | `{r['model_a']}` vs `{r['model_b']}` | "
            f"`{r['split']}` | `{r['endpoint']}` | `{r['pooled_mean_diff']:+.4f}` `[{ci[0]:+.4f}, {ci[1]:+.4f}]` | "
            f"{p_raw} | {hp} | **{r['verdict']}** |"
        )
    lines.extend(["", "## Composite Hypothesis Verdicts", ""])
    for hk, hv in hypothesis_verdicts.items():
        lines.append(f"- **{hk}:** `{hv}`")
    (run_dir / "confirmatory_decision_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Confirmatory Analysis Pipeline v4.0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--n-boot", type=int, default=None)
    args = parser.parse_args()

    rep = analyze_confirmatory_run(args.run_dir, config_path=args.config, n_boot_override=args.n_boot)
    print(f"[analyze_confirmatory_v3] Analyzed {args.run_dir} ({rep['n_pools_analyzed']} pools, complete={rep['run_completeness']['complete']})")
    for row in rep["primary_decision_table"]:
        print(
            f"  {row['test_id']} ({row['hypothesis']}): diff={row['pooled_mean_diff']:+.4f} "
            f"Unadj95CI={row['pooled_unadjusted_ci95']} -> {row['verdict']}"
        )


if __name__ == "__main__":
    main()
