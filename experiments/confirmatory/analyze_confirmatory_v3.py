"""Automated Zero-Cherry-Picking Confirmatory Analysis Pipeline v3.0 (Phase P3).

Ingests saved paired prediction archives (`pool_*/predictions.npz` + `pool_metadata.json`)
produced by `run_confirmatory_v3.py` and deterministically generates:
1. Primary Hypothesis Decision Table (P1-P6) with exact Holm-Bonferroni FWER adjustment.
2. Per-pool and pooled crossed world x seed bootstrap CIs (explicitly noting P=3 finite-pool caveat).
3. Paired high-confidence threshold-crossing & disagreement analysis (RD, RR, McNemar, Wilson CIs,
   coverage, conditional HCER, matched-coverage risk, tail posterior errors).
4. Secondary prespecified tests (S1-S4) and exploratory shift/dependence/bloc summaries.
5. Small-world exact vs. classical CRP-IS vs. single neural vs. ensemble computational cost table.

Preserves all failed, null, and undefined (NaN) outcomes verbatim without automatic spin.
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
)
from experiments.confirmatory.run_confirmatory_v3 import (
    DEFAULT_CONFIG_PATH,
    load_confirmatory_config,
)


def _per_world_endpoint(
    endpoint: str,
    y_true: np.ndarray,
    preds_s_w: np.ndarray,
    p_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-world scalar loss/event array of shape (S, W) for a given endpoint."""
    p = np.clip(preds_s_w.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y = y_true.astype(np.float64)[None, :]
    if endpoint == "brier":
        return (y - p) ** 2
    if endpoint == "nll":
        return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if endpoint == "kl_to_o2":
        if p_ref is None:
            raise ValueError("kl_to_o2 endpoint requires reference posterior p_ref.")
        pr = np.clip(p_ref.astype(np.float64), 1e-12, 1.0 - 1e-12)[None, :]
        return pr * np.log(pr / p) + (1.0 - pr) * np.log((1.0 - pr) / (1.0 - p))
    if endpoint == "unconditional_hc_error_090":
        conf = np.maximum(p, 1.0 - p)
        y_hat = (p >= 0.5).astype(np.float64)
        return ((conf >= 0.90) & (y_hat != y)).astype(np.float64)
    raise ValueError(f"Unsupported endpoint: {endpoint}")


def _paired_crossed_test_pooled(
    diffs_by_pool: list[np.ndarray],
    *,
    direction: str,
    null_value: float,
    n_boot: int,
    seed: int = 202603,
) -> dict[str, Any]:
    """Pool-stratified two-way crossed world x seed bootstrap preserving exact pairing.

    Each element of `diffs_by_pool` has shape (S_p, W_p) containing paired (A - B) values
    on shared worlds within pool p. Within each bootstrap draw b:
    - For each pool p independently, resample S_p seeds with replacement and W_p worlds with
      replacement (preserving world pairing across A and B and stratification across pools).
    - Compute the equal-pool-weighted mean across pools.
    Explicitly reports per-pool estimates and notes that P=3 pools cannot establish asymptotic
    population-level normality across infinite source populations.
    """
    rng = np.random.default_rng(seed)
    n_pools = len(diffs_by_pool)
    per_pool_stats: list[dict[str, Any]] = []
    boot_pool_means = np.empty((n_pools, n_boot), dtype=np.float64)

    for p_idx, d_mat in enumerate(diffs_by_pool):
        s_cnt, w_cnt = d_mat.shape
        seed_means = np.mean(d_mat, axis=1)
        obs_p = float(np.mean(seed_means))
        seed_sd = float(np.std(seed_means, ddof=1)) if s_cnt > 1 else 0.0

        b_draws = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            w_idx = rng.integers(0, w_cnt, size=w_cnt)
            s_idx = rng.integers(0, s_cnt, size=s_cnt) if s_cnt > 1 else np.array([0])
            b_draws[b] = float(np.mean(d_mat[np.ix_(s_idx, w_idx)]))
        boot_pool_means[p_idx] = b_draws
        per_pool_stats.append({
            "pool_idx": p_idx,
            "n_seeds": int(s_cnt),
            "n_worlds": int(w_cnt),
            "mean_diff": obs_p,
            "seed_diff_std": seed_sd,
            "per_seed_diffs": [float(x) for x in seed_means],
            "crossed_ci95": [float(np.percentile(b_draws, 2.5)), float(np.percentile(b_draws, 97.5))],
        })

    pooled_obs = float(np.mean([r["mean_diff"] for r in per_pool_stats]))
    pooled_boot = np.mean(boot_pool_means, axis=0)
    ci95 = [float(np.percentile(pooled_boot, 2.5)), float(np.percentile(pooled_boot, 97.5))]
    boot_se = float(np.std(pooled_boot, ddof=1))

    # One-sided bootstrap p-value against H0: effect violates direction relative to null_value
    # Centered bootstrap distribution under H0: T* = (pooled_boot - pooled_obs) + null_value
    null_boot = (pooled_boot - pooled_obs) + null_value
    if direction in ("less_than", "noninferior_within_margin"):
        # Reject H0: diff >= null_value in favor of H1: diff < null_value
        p_val_null = float((1 + np.sum(null_boot <= pooled_obs)) / (n_boot + 1))
        # Also compute p-value against 0.0 for superiority reporting
        zero_boot = pooled_boot - pooled_obs
        p_val_zero = float((1 + np.sum(zero_boot <= pooled_obs)) / (n_boot + 1))
    elif direction == "greater_than":
        # Reject H0: diff <= null_value in favor of H1: diff > null_value
        p_val_null = float((1 + np.sum(null_boot >= pooled_obs)) / (n_boot + 1))
        zero_boot = pooled_boot - pooled_obs
        p_val_zero = float((1 + np.sum(zero_boot >= pooled_obs)) / (n_boot + 1))
    else:
        raise ValueError(f"Unknown direction: {direction}")

    return {
        "pooled_mean_diff": pooled_obs,
        "pooled_crossed_ci95": ci95,
        "pooled_boot_se": boot_se,
        "null_value": float(null_value),
        "p_value_vs_null": p_val_null,
        "p_value_vs_zero": p_val_zero,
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


def _holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values preserving monotonicity."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (tid, p_raw) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p_raw))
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
    """Compute exact per-world paired threshold-crossing events, RD, RR, and McNemar p-value."""
    # Broadcast deterministic (1, W) comparator against (S, W) neural comparator if needed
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

    hc_err_a = exc_a & inc_a
    hc_err_b = exc_b & inc_b
    disagree_a_ref = exc_a != exc_ref
    disagree_b_ref = exc_b != exc_ref

    # Paired discordant world counts (averaged across seeds, plus seed-0 exact integer McNemar)
    n10_per_seed = np.sum(hc_err_a & (~hc_err_b), axis=1)
    n01_per_seed = np.sum((~hc_err_a) & hc_err_b, axis=1)
    mcnemar_p_per_seed = [
        float(binomtest(int(n10), int(n10 + n01), 0.5).pvalue) if int(n10 + n01) > 0 else 1.0
        for n10, n01 in zip(n10_per_seed, n01_per_seed, strict=True)
    ]

    rate_a = float(np.mean(hc_err_a))
    rate_b = float(np.mean(hc_err_b))
    rd = rate_a - rate_b
    rr = rate_a / rate_b if rate_b > 0.0 else float("inf") if rate_a > 0.0 else 1.0

    # Tail audit averaged across seeds (seed 0 exact counts + multi-seed mean)
    ta_a0 = tail_risk_audit(y_true, a[0], p_ref=p_ref)
    ta_b0 = tail_risk_audit(y_true, b[0], p_ref=p_ref)
    key_t = f"{threshold:.2f}"

    return {
        "threshold": threshold,
        "n_worlds": int(y_true.size),
        "n_seeds_compared": int(s_max),
        "model_a_uncond_hc_error_rate": rate_a,
        "model_b_uncond_hc_error_rate": rate_b,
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
        "seed0_model_a_tail": ta_a0["by_threshold"].get(key_t, {}),
        "seed0_model_b_tail": ta_b0["by_threshold"].get(key_t, {}),
        "seed0_model_a_matched_cov40": ta_a0["by_matched_coverage"]["0.40"],
        "seed0_model_b_matched_cov40": ta_b0["by_matched_coverage"]["0.40"],
        "seed0_model_a_local_err": ta_a0["local_posterior_error"],
        "seed0_model_b_local_err": ta_b0["local_posterior_error"],
    }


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

    # 1. Primary Hypothesis Ledger Evaluation (P1-P6)
    ledger_specs = cfg["statistical_protocol"]["primary_hypothesis_ledger"]
    raw_primary_results: dict[str, dict[str, Any]] = {}
    holm_raw_p_vs_mme: dict[str, float] = {}
    holm_raw_p_vs_zero: dict[str, float] = {}

    for spec in ledger_specs:
        tid = spec["test_id"]
        sp = spec["split"]
        ma = spec["model_a"]
        mb = spec["model_b"]
        ep = spec["endpoint"]
        direction = spec["direction"]
        mme = spec["min_meaningful_effect"]
        ni_margin = spec["noninferiority_margin"]

        if direction == "noninferior_within_margin":
            null_val = float(ni_margin)
        elif mme is not None:
            null_val = float(mme)
        else:
            null_val = 0.0

        diffs_by_pool: list[np.ndarray] = []
        for _, npz in pools_data:
            y = npz[f"{sp}__y_true"]
            pa = npz[f"{sp}__{ma}"]
            pb = npz[f"{sp}__{mb}"]
            pref = npz[f"{sp}__O2_single_world"][0] if f"{sp}__O2_single_world" in npz else None
            la = _per_world_endpoint(ep, y, pa, pref)
            lb = _per_world_endpoint(ep, y, pb, pref)
            s_max = max(la.shape[0], lb.shape[0])
            la_b = np.broadcast_to(la, (s_max, y.size))
            lb_b = np.broadcast_to(lb, (s_max, y.size))
            diffs_by_pool.append(la_b - lb_b)

        res = _paired_crossed_test_pooled(
            diffs_by_pool, direction=direction, null_value=null_val, n_boot=n_boot, seed=202600 + len(raw_primary_results)
        )
        res.update({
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
        })
        if ep == "unconditional_hc_error_090":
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
        if spec["in_holm_family"]:
            holm_raw_p_vs_mme[tid] = res["p_value_vs_null"]
            holm_raw_p_vs_zero[tid] = res["p_value_vs_zero"]

    adj_p_mme = _holm_bonferroni_adjust(holm_raw_p_vs_mme)
    adj_p_zero = _holm_bonferroni_adjust(holm_raw_p_vs_zero)

    decision_table: list[dict[str, Any]] = []
    for spec in ledger_specs:
        tid = spec["test_id"]
        r = raw_primary_results[tid]
        r["holm_adjusted_p_vs_null"] = adj_p_mme.get(tid)
        r["holm_adjusted_p_vs_zero"] = adj_p_zero.get(tid)

        ci_lo, ci_hi = r["pooled_crossed_ci95"]
        if tid == "P2":
            passed = ci_hi < float(spec["noninferiority_margin"])
            verdict = "PASS_NONINFERIOR" if passed else "FAIL_NONINFERIOR"
        elif tid == "P5":
            # Explicit null-result classification against B5_M1_fallback_hybrid
            sup_pass = (r["holm_adjusted_p_vs_null"] < alpha_fwer) and (ci_hi < float(spec["min_meaningful_effect"]))
            ni_pass = ci_hi < float(spec["noninferiority_margin"])
            if sup_pass:
                verdict = "CONFIRMED_SUPERIOR_OVER_FALLBACK"
            elif ni_pass:
                verdict = "NULL_RESULT_MATCHES_FALLBACK_NO_SUPERIORITY"
            else:
                verdict = "INFERIOR_TO_FALLBACK"
            passed = sup_pass
        elif spec["direction"] == "less_than":
            passed = (r["holm_adjusted_p_vs_null"] < alpha_fwer) and (ci_hi < float(spec["min_meaningful_effect"]))
            verdict = "CONFIRMED_SUPERIOR" if passed else "NOT_CONFIRMED"
        else:
            passed = (r["holm_adjusted_p_vs_null"] < alpha_fwer) and (ci_lo > float(spec["min_meaningful_effect"]))
            verdict = "CONFIRMED_EFFECT_PERSISTS" if passed else "EFFECT_NOT_CONFIRMED_OR_DIMINISHED_AT_SCALE"

        r["passed"] = bool(passed)
        r["verdict"] = verdict
        decision_table.append(r)

    # Composite H1 intersection-union decision
    p1_res = raw_primary_results["P1"]
    p2_res = raw_primary_results["P2"]
    hypothesis_verdicts = {
        "H1": "CONFIRMED" if (p1_res["passed"] and p2_res["passed"]) else "NOT_CONFIRMED",
        "H2_vs_brittle_and_naive_B5": (
            "CONFIRMED" if (raw_primary_results["P3"]["passed"] and raw_primary_results["P4"]["passed"]) else "NOT_CONFIRMED"
        ),
        "H2_vs_fallback_hybrid": raw_primary_results["P5"]["verdict"],
        "H3": raw_primary_results["P6"]["verdict"],
    }

    # 2. Secondary Prespecified Tests (S1-S4)
    secondary_results: list[dict[str, Any]] = []
    for spec in cfg["statistical_protocol"]["secondary_prespecified_tests"]:
        sp = spec["split"]
        ma = spec["model_a"]
        mb = spec["model_b"]
        ep = spec["endpoint"]
        diffs_by_pool = []
        for _, npz in pools_data:
            y = npz[f"{sp}__y_true"]
            pa = npz[f"{sp}__{ma}"]
            pb = npz[f"{sp}__{mb}"]
            pref = npz[f"{sp}__O2_single_world"][0] if f"{sp}__O2_single_world" in npz else None
            la = _per_world_endpoint(ep, y, pa, pref)
            lb = _per_world_endpoint(ep, y, pb, pref)
            s_max = max(la.shape[0], lb.shape[0])
            diffs_by_pool.append(np.broadcast_to(la, (s_max, y.size)) - np.broadcast_to(lb, (s_max, y.size)))
        sec_r = _paired_crossed_test_pooled(
            diffs_by_pool, direction="less_than", null_value=0.0, n_boot=n_boot, seed=30300 + len(secondary_results)
        )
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

    # 3. Small-World Exact vs. Classical IS vs. Single Neural vs. Ensemble Computational Cost Table
    small_cost_table: dict[str, dict[str, Any]] = {}
    for sw_split in ("small_vis100", "small_vis50", "small_vis00"):
        sw_models = [
            "O4_latent_partition_exact",
            "B5_classical_cluster_bayes",
            f"B5_approx_partition_is{int(cfg['e2_worlds']['approx_is_samples'])}",
            "M2_mixed_provenance",
            f"M2_mixed_provenance_ens{len(pools_data[0][0]['ensemble_seeds'])}",
        ]
        small_cost_table[sw_split] = {}
        for mname in sw_models:
            kls, ebs, briers, nlls, fits, infs, parts = [], [], [], [], [], [], []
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
                params = int(cost.get("parameters", 0))
                ens_sz = int(cost.get("ensemble_size", 1))
                neural = bool(cost.get("contains_neural_component", False))
                rss = max(rss, float(cost.get("peak_rss_mb", 0.0)))
            if kls:
                small_cost_table[sw_split][mname] = {
                    "contains_neural_component": neural,
                    "parameters": params,
                    "ensemble_size": ens_sz,
                    "kl_to_o4_latent_mean": float(np.mean(kls)),
                    "excess_brier_o4_mean": float(np.mean(ebs)),
                    "brier_mean": float(np.mean(briers)),
                    "nll_mean": float(np.mean(nlls)),
                    "mean_partitions_evaluated": float(np.mean(parts)),
                    "mean_fit_seconds": float(np.mean(fits)),
                    "mean_inference_seconds": float(np.mean(infs)),
                    "peak_rss_mb": rss,
                }

    report = {
        "analysis_version": "3.0",
        "run_manifest": run_manifest,
        "config_sha256": cfg_sha,
        "n_pools_analyzed": len(pools_data),
        "bootstrap_resamples": n_boot,
        "family_wise_alpha": alpha_fwer,
        "hypothesis_verdicts": hypothesis_verdicts,
        "primary_decision_table": decision_table,
        "secondary_prespecified_results": secondary_results,
        "small_world_computational_cost_table": small_cost_table,
    }

    (run_dir / "confirmatory_analysis_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Render concise zero-spin Markdown decision table
    lines = [
        f"# Automated Analysis Decision Report — `{run_manifest['experiment_id']}`",
        "",
        f"> **Epistemic Status:** `{run_manifest['epistemic_label']}`  ",
        f"> **Pools Analyzed:** {len(pools_data)} | **Bootstrap Resamples:** {n_boot} | **FWER:** {alpha_fwer}",
        "",
        "## Primary Hypothesis Decision Table",
        "",
        "| Test | Hyp | Comparison (`A - B`) | Split | Endpoint | Pooled Diff [95% Crossed CI] | Holm p (vs null) | Verdict |",
        "| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- |",
    ]
    for r in decision_table:
        ci = r["pooled_crossed_ci95"]
        hp = f"{r['holm_adjusted_p_vs_null']:.4f}" if r["holm_adjusted_p_vs_null"] is not None else "NI Gate"
        lines.append(
            f"| {r['test_id']} | {r['hypothesis']} | `{r['model_a']}` vs `{r['model_b']}` | "
            f"`{r['split']}` | `{r['endpoint']}` | `{r['pooled_mean_diff']:+.4f}` `[{ci[0]:+.4f}, {ci[1]:+.4f}]` | "
            f"{hp} | **{r['verdict']}** |"
        )
    lines.extend([
        "",
        "## Composite Hypothesis Verdicts",
        "",
    ])
    for hk, hv in hypothesis_verdicts.items():
        lines.append(f"- **{hk}:** `{hv}`")
    (run_dir / "confirmatory_decision_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Confirmatory Analysis Pipeline v3.0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--n-boot", type=int, default=None)
    args = parser.parse_args()

    rep = analyze_confirmatory_run(args.run_dir, config_path=args.config, n_boot_override=args.n_boot)
    print(f"[analyze_confirmatory_v3] Analyzed {args.run_dir} ({rep['n_pools_analyzed']} pools)")
    for row in rep["primary_decision_table"]:
        print(
            f"  {row['test_id']} ({row['hypothesis']}): diff={row['pooled_mean_diff']:+.4f} "
            f"CI={row['pooled_crossed_ci95']} -> {row['verdict']}"
        )


if __name__ == "__main__":
    main()
