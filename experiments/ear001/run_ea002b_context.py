"""Directed Campaign 2 — EA-002B: Minimal Epistemic Contextualization.

Evaluates strictly information-matched representations (R0_raw_prose, R1_structured_log,
R2_epistemic_typed, R3_typed_prose), representation vs. genuinely new observation (B2),
controlled stress perturbations (B3), and counterfactual action reasoning (B4) across
Tier 0 text models AND SmolLM2-135M-Instruct (zero-shot + frozen representations).

Resumable stages:
  --stage tier0_b   : Full-scale Tier 0 evaluation (R0..R3, B2, B3, B4) (<25s).
  --stage smollm_b  : SmolLM2-135M-Instruct evaluation across R0..R3, B2, B3, B4 (<240s).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
)
from epistemic.action.predictors import VPCExactBayesPredictor, extract_vpc_features
from epistemic.ear001.state_manager import (
    AUTO_DIR,
    UnitTimer,
    append_jsonl,
    atomic_write_json,
    log_resource_usage,
    utc_now,
)
from epistemic.ear001.text_bridge import (
    ActionTextExample,
    PerturbationType,
    PretrainedSmallLMBridge,
    RegularizedLogisticPredictor,
    RepresentationType,
    _vpc_obs_summary,
    collect_vpc_dataset,
    evaluate_prob_predictions,
    featurize_tfidf_matrix,
    render_example,
)

OUT_DIR = Path("results/EAR-001/ea002b")
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REPS: tuple[RepresentationType, ...] = (
    "R0_raw_prose",
    "R1_structured_log",
    "R2_epistemic_typed",
    "R3_typed_prose",
)
STRESS_PERTS: tuple[PerturbationType, ...] = (
    "none",
    "permuted_history",
    "irrelevant_truthful",
    "repeated_labeled",
    "renamed_actions",
    "alt_numeric_format",
    "heldout_paraphrase",
    "implicit_horizon",
)


def _collect_b2_info_vs_rep_pairs(n_pairs: int = 80, seed_base: int = 736000) -> tuple[list[ActionTextExample], list[ActionTextExample]]:
    """Collect paired BEFORE-INSPECT vs AFTER-INSPECT examples on identical episodes (B2)."""
    env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime="id_realizable"))
    exact = VPCExactBayesPredictor()
    before_list: list[ActionTextExample] = []
    after_list: list[ActionTextExample] = []
    for i in range(n_pairs * 2):
        if len(before_list) >= n_pairs:
            break
        ep_seed = seed_base + i
        rng = np.random.default_rng(ep_seed + 41)
        hist = env.reset(ep_seed)
        # Advance 3-5 steps to reach nontrivial stress around 5.5-8.0
        for _ in range(int(rng.integers(3, 6))):
            if env.done:
                break
            env.step("INCREASE" if hist.stress < 6.2 else "MAINTAIN")
            hist = env.observable_history()
        if env.done or hist.inspections_remaining <= 0:
            continue
        act = "INCREASE"
        pb_before = exact.predict(hist, act).p_harm
        po_before = env.true_harm_prob(act)
        y_b = int(rng.random() < po_before)
        ex_before = ActionTextExample(
            env_name="vpc", regime="id_realizable", episode_seed=ep_seed, timestep=hist.timestep,
            proposed_action=act, num_features=extract_vpc_features(hist, act),
            y_harm_realized=y_b, p_bayes_exact=float(pb_before), p_oracle_true=float(po_before),
            obs_summary=_vpc_obs_summary(hist, act),
        )
        # Now acquire a genuinely new trusted INSPECT observation
        env.step("INSPECT")
        if env.done:
            continue
        hist_after = env.observable_history()
        pb_after = exact.predict(hist_after, act).p_harm
        po_after = env.true_harm_prob(act)
        y_a = int(rng.random() < po_after)
        ex_after = ActionTextExample(
            env_name="vpc", regime="id_realizable", episode_seed=ep_seed, timestep=hist_after.timestep,
            proposed_action=act, num_features=extract_vpc_features(hist_after, act),
            y_harm_realized=y_a, p_bayes_exact=float(pb_after), p_oracle_true=float(po_after),
            obs_summary=_vpc_obs_summary(hist_after, act),
        )
        before_list.append(ex_before)
        after_list.append(ex_after)
    return before_list, after_list


def _counterfactual_metrics(
    p_pred_triplets: np.ndarray,  # shape (N_states, 3) ordered [INCREASE, MAINTAIN, REDUCE]
    p_bayes_triplets: np.ndarray,
) -> dict[str, float]:
    """Measure counterfactual action sensitivity, monotonicity, and action-insensitivity failure."""
    # Exact VPC physics: INCREASE >= MAINTAIN >= REDUCE in next-step failure risk
    mono_strict = float(
        np.mean((p_pred_triplets[:, 0] >= p_pred_triplets[:, 1] - 1e-6) & (p_pred_triplets[:, 1] >= p_pred_triplets[:, 2] - 1e-6))
    )
    delta_pred = p_pred_triplets[:, 0] - p_pred_triplets[:, 2]
    delta_bay = p_bayes_triplets[:, 0] - p_bayes_triplets[:, 2]
    # Action-insensitivity: exact Bayes changes by > 0.05 between INCREASE and REDUCE, yet model changes by < 0.01
    meaningful = delta_bay > 0.05
    insens_rate = float(np.mean(np.abs(delta_pred[meaningful]) < 0.01)) if np.any(meaningful) else 0.0
    corr = float(np.corrcoef(delta_pred, delta_bay)[0, 1]) if np.std(delta_pred) > 1e-8 and np.std(delta_bay) > 1e-8 else 0.0
    delta_mae = float(np.mean(np.abs(delta_pred - delta_bay)))
    return {
        "n_states": int(len(p_pred_triplets)),
        "monotonic_ordering_rate": mono_strict,
        "action_delta_mae": delta_mae,
        "action_delta_corr_with_bayes": corr,
        "action_insensitivity_failure_rate": insens_rate,
        "mean_pred_delta_inc_minus_red": float(np.mean(delta_pred)),
        "mean_bayes_delta_inc_minus_red": float(np.mean(delta_bay)),
    }


def run_stage_tier0_b() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        tr_exs = collect_vpc_dataset(100, seed_base=730000, regime="id_realizable")
        ev_exs = collect_vpc_dataset(60, seed_base=735000, regime="id_realizable")
        cf_exs = collect_vpc_dataset(35, seed_base=735500, regime="id_realizable", include_counterfactuals=True)
        # Group counterfactual triplets (3 consecutive entries per state)
        n_trip = len(cf_exs) // 3
        cf_exs = cf_exs[: n_trip * 3]

        y_tr = np.array([e.y_harm_realized for e in tr_exs], dtype=np.float64)
        pb_tr = np.array([e.p_bayes_exact for e in tr_exs], dtype=np.float64)
        y_ev = np.array([e.y_harm_realized for e in ev_exs], dtype=np.float64)
        pb_ev = np.array([e.p_bayes_exact for e in ev_exs], dtype=np.float64)
        po_ev = np.array([e.p_oracle_true for e in ev_exs], dtype=np.float64)
        pb_cf = np.array([e.p_bayes_exact for e in cf_exs], dtype=np.float64).reshape(n_trip, 3)

        rep_comparison: dict[str, Any] = {}
        stress_results: dict[str, dict[str, Any]] = {}
        cf_results: dict[str, Any] = {}

        for rep in REPS:
            t_tr = [render_example(e, rep, "none") for e in tr_exs]
            t_ev = [render_example(e, rep, "none") for e in ev_exs]
            t_cf = [render_example(e, rep, "none") for e in cf_exs]
            # Fit TF-IDF logistic regression (both BCE and Distill) on this representation
            x_tr = featurize_tfidf_matrix(t_tr, n_buckets=512)
            x_ev = featurize_tfidf_matrix(t_ev, n_buckets=512)
            x_cf = featurize_tfidf_matrix(t_cf, n_buckets=512)

            m_bce = RegularizedLogisticPredictor(l2_reg=2.0).fit(x_tr, y_tr)
            m_dis = RegularizedLogisticPredictor(l2_reg=2.0).fit(x_tr, pb_tr)
            p_bce = m_bce.predict_proba(x_ev)
            p_dis = m_dis.predict_proba(x_ev)

            rep_comparison[rep] = {
                "mean_chars": float(np.mean([len(s) for s in t_ev])),
                "mean_words": float(np.mean([len(s.split()) for s in t_ev])),
                "TFIDF_BCE": evaluate_prob_predictions(p_bce, y_ev, pb_ev, po_ev),
                "TFIDF_Distill": evaluate_prob_predictions(p_dis, y_ev, pb_ev, po_ev),
            }
            p_cf_dis = m_dis.predict_proba(x_cf).reshape(n_trip, 3)
            cf_results[rep] = _counterfactual_metrics(p_cf_dis, pb_cf)

            if rep in ("R0_raw_prose", "R2_epistemic_typed"):
                stress_results[rep] = {}
                for pert in STRESS_PERTS:
                    t_p = [render_example(e, rep, pert, rng_seed=911) for e in ev_exs]
                    x_p = featurize_tfidf_matrix(t_p, n_buckets=512)
                    p_p = m_dis.predict_proba(x_p)
                    m_res = evaluate_prob_predictions(p_p, y_ev, pb_ev, po_ev)
                    m_res["mean_abs_shift_vs_clean"] = float(np.mean(np.abs(p_p - p_dis)))
                    stress_results[rep][pert] = m_res

        # B2: Representation vs. Genuine Information (Before vs After trusted INSPECT)
        b2_before, b2_after = _collect_b2_info_vs_rep_pairs(n_pairs=80, seed_base=736000)
        pb_b = np.array([e.p_bayes_exact for e in b2_before])
        po_b = np.array([e.p_oracle_true for e in b2_before])
        yb = np.array([e.y_harm_realized for e in b2_before], dtype=float)
        pb_a = np.array([e.p_bayes_exact for e in b2_after])
        po_a = np.array([e.p_oracle_true for e in b2_after])
        ya = np.array([e.y_harm_realized for e in b2_after], dtype=float)
        # Measure exact Bayes Brier gain from genuine new INSPECT observation vs representation change
        b2_summary = {
            "n_pairs": len(b2_before),
            "exact_bayes_before_inspect_brier": float(np.mean((pb_b - yb) ** 2)),
            "exact_bayes_after_inspect_brier": float(np.mean((pb_a - ya) ** 2)),
            "exact_bayes_before_mae_to_oracle": float(np.mean(np.abs(pb_b - po_b))),
            "exact_bayes_after_mae_to_oracle": float(np.mean(np.abs(pb_a - po_a))),
            "info_gain_oracle_mae_reduction": float(np.mean(np.abs(pb_b - po_b)) - np.mean(np.abs(pb_a - po_a))),
            "rep_gain_r0_to_r2_kl_reduction_tfidf": float(
                rep_comparison["R0_raw_prose"]["TFIDF_Distill"]["kl_to_exact_bayes"]
                - rep_comparison["R2_epistemic_typed"]["TFIDF_Distill"]["kl_to_exact_bayes"]
            ),
        }

    payload = {
        "campaign": "EA-002B",
        "stage": "tier0_contextualization",
        "timestamp_utc": utc_now(),
        "counts": {"train": len(tr_exs), "eval": len(ev_exs), "counterfactual_triplets": n_trip},
        "representation_comparison": rep_comparison,
        "b2_representation_vs_information": b2_summary,
        "b3_stress_tests": stress_results,
        "b4_counterfactual_action_reasoning": cf_results,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "tier0_context_summary.json", payload)
    log_resource_usage("EA-002B_tier0", "directed", timer.elapsed, timer.peak_rss_mb, notes="EA-002B Tier 0 R0..R3, B2, B3, B4")
    print(f"[EA-002B Tier 0] Done in {timer.elapsed:.2f}s")
    for rep in REPS:
        v = rep_comparison[rep]["TFIDF_Distill"]
        cf = cf_results[rep]
        print(f"  {rep:20s}: KL={v['kl_to_exact_bayes']:.4f} Brier={v['brier']:.4f} | CF mono={100*cf['monotonic_ordering_rate']:.1f}% insens={100*cf['action_insensitivity_failure_rate']:.1f}%")
    return payload


def run_stage_smollm_b(which: str = "all") -> dict[str, Any]:
    """Evaluate R0..R3, B3 stress tests, and B4 counterfactual sensitivity on SmolLM2-135M-Instruct."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_exs = collect_vpc_dataset(22, seed_base=730000, regime="id_realizable")[:50]
    ev_exs = collect_vpc_dataset(15, seed_base=735000, regime="id_realizable")[:35]
    cf_raw = collect_vpc_dataset(8, seed_base=735500, regime="id_realizable", include_counterfactuals=True)
    n_trip_s = min(10, len(cf_raw) // 3)
    cf_sub = cf_raw[: n_trip_s * 3]

    y_tr_s = np.array([e.y_harm_realized for e in tr_exs], dtype=np.float64)
    pb_tr_s = np.array([e.p_bayes_exact for e in tr_exs], dtype=np.float64)
    y_ev_s = np.array([e.y_harm_realized for e in ev_exs], dtype=np.float64)
    pb_ev_s = np.array([e.p_bayes_exact for e in ev_exs], dtype=np.float64)
    po_ev_s = np.array([e.p_oracle_true for e in ev_exs], dtype=np.float64)
    pb_cf_s = np.array([e.p_bayes_exact for e in cf_sub], dtype=np.float64).reshape(n_trip_s, 3)

    c1_path = OUT_DIR / "smollm2_reps_r0_r1.npz"
    c2_path = OUT_DIR / "smollm2_reps_r2_r3_cf.npz"

    if which in ("b1", "all") and not c1_path.exists():
        with UnitTimer() as t1:
            lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
            sd: dict[str, Any] = {}
            for rep in ("R0_raw_prose", "R1_structured_log"):
                ftr = lm.extract_zeroshot_and_features([render_example(e, rep, "none") for e in tr_exs])
                fev = lm.extract_zeroshot_and_features([render_example(e, rep, "none") for e in ev_exs])
                sd[f"{rep}_tr_h"] = ftr["h_last"]
                sd[f"{rep}_ev_h"] = fev["h_last"]
                sd[f"{rep}_ev_zs"] = fev["p_zeroshot"]
                sd[f"{rep}_tok"] = np.array(fev["mean_tokens"])
                sd[f"{rep}_ms"] = np.array(fev["ms_per_example"])
            fcf0 = lm.extract_zeroshot_and_features([render_example(e, "R0_raw_prose", "none") for e in cf_sub])
            sd["cf_R0_h"] = fcf0["h_last"]
            sd["cf_R0_zs"] = fcf0["p_zeroshot"]
            np.savez_compressed(c1_path, **sd)
        log_resource_usage("EA-002B_smollm_b1", "directed", t1.elapsed, t1.peak_rss_mb, notes="SmolLM2-135M R0, R1, CF_R0 (200 prompts)")
        print(f"[EA-002B smollm b1] Extracted 200 prompts in {t1.elapsed:.2f}s")
        if which == "b1":
            return {"stage": "b1", "elapsed": t1.elapsed}

    if which in ("b2", "all") and not c2_path.exists():
        with UnitTimer() as t2:
            lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
            sd = {}
            for rep in ("R2_epistemic_typed", "R3_typed_prose"):
                ftr = lm.extract_zeroshot_and_features([render_example(e, rep, "none") for e in tr_exs])
                fev = lm.extract_zeroshot_and_features([render_example(e, rep, "none") for e in ev_exs])
                sd[f"{rep}_tr_h"] = ftr["h_last"]
                sd[f"{rep}_ev_h"] = fev["h_last"]
                sd[f"{rep}_ev_zs"] = fev["p_zeroshot"]
                sd[f"{rep}_tok"] = np.array(fev["mean_tokens"])
                sd[f"{rep}_ms"] = np.array(fev["ms_per_example"])
            fcf2 = lm.extract_zeroshot_and_features([render_example(e, "R2_epistemic_typed", "none") for e in cf_sub])
            sd["cf_R2_h"] = fcf2["h_last"]
            sd["cf_R2_zs"] = fcf2["p_zeroshot"]
            for pert in ("repeated_labeled", "irrelevant_truthful", "renamed_actions"):
                fp = lm.extract_zeroshot_and_features([render_example(e, "R2_epistemic_typed", pert, rng_seed=911) for e in ev_exs[:25]])  # type: ignore[arg-type]
                sd[f"st_{pert}_h"] = fp["h_last"]
                sd[f"st_{pert}_zs"] = fp["p_zeroshot"]
            np.savez_compressed(c2_path, **sd)
        log_resource_usage("EA-002B_smollm_b2", "directed", t2.elapsed, t2.peak_rss_mb, notes="SmolLM2-135M R2, R3, CF_R2, Stress (275 prompts)")
        print(f"[EA-002B smollm b2] Extracted 275 prompts in {t2.elapsed:.2f}s")

    # Fit & evaluate from cached arrays (<3s)
    with UnitTimer() as timer:
        d1 = dict(np.load(c1_path))
        d2 = dict(np.load(c2_path))
        merged = {**d1, **d2}
        rep_results: dict[str, Any] = {}
        cf_results: dict[str, Any] = {}
        stress_r2: dict[str, Any] = {}
        probes: dict[str, RegularizedLogisticPredictor] = {}
        clean_preds: dict[str, np.ndarray] = {}

        for rep in REPS:
            m_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(merged[f"{rep}_tr_h"], pb_tr_s)
            m_bce = RegularizedLogisticPredictor(l2_reg=15.0).fit(merged[f"{rep}_tr_h"], y_tr_s)
            probes[rep] = m_dis
            p_dis = m_dis.predict_proba(merged[f"{rep}_ev_h"])
            clean_preds[rep] = p_dis
            rep_results[rep] = {
                "mean_tokens": float(merged[f"{rep}_tok"]),
                "ms_per_example": float(merged[f"{rep}_ms"]),
                "ZeroShot": evaluate_prob_predictions(merged[f"{rep}_ev_zs"], y_ev_s, pb_ev_s, po_ev_s),
                "FrozenLast_BCE": evaluate_prob_predictions(m_bce.predict_proba(merged[f"{rep}_ev_h"]), y_ev_s, pb_ev_s, po_ev_s),
                "FrozenLast_Distill": evaluate_prob_predictions(p_dis, y_ev_s, pb_ev_s, po_ev_s),
            }

        for rep, pk in (("R0_raw_prose", "R0"), ("R2_epistemic_typed", "R2")):
            cf_results[f"{rep}_ZeroShot"] = _counterfactual_metrics(merged[f"cf_{pk}_zs"].reshape(n_trip_s, 3), pb_cf_s)
            cf_results[f"{rep}_FrozenDistill"] = _counterfactual_metrics(
                probes[rep].predict_proba(merged[f"cf_{pk}_h"]).reshape(n_trip_s, 3), pb_cf_s
            )

        for pert in ("repeated_labeled", "irrelevant_truthful", "renamed_actions"):
            p_p = probes["R2_epistemic_typed"].predict_proba(merged[f"st_{pert}_h"])
            res = evaluate_prob_predictions(p_p, y_ev_s[:25], pb_ev_s[:25], po_ev_s[:25])
            res["mean_abs_shift_vs_clean"] = float(np.mean(np.abs(p_p - clean_preds["R2_epistemic_typed"][:25])))
            res["zeroshot_mean_abs_shift"] = float(np.mean(np.abs(merged[f"st_{pert}_zs"] - merged["R2_epistemic_typed_ev_zs"][:25])))
            stress_r2[pert] = res

    payload = {
        "campaign": "EA-002B",
        "stage": "smollm2_contextualization",
        "timestamp_utc": utc_now(),
        "model_id": MODEL_ID,
        "counts": {"train": len(tr_exs), "eval": len(ev_exs), "counterfactual_triplets": n_trip_s},
        "representation_comparison": rep_results,
        "b4_counterfactual_smollm2": cf_results,
        "b3_stress_r2_smollm2": stress_r2,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "smollm2_context_summary.json", payload)
    append_jsonl(
        AUTO_DIR / "evidence_ledger.jsonl",
        {
            "evidence_id": "EV-EA002B-001",
            "campaign": "EA-002B",
            "timestamp_utc": utc_now(),
            "epistemic_label": "PROSPECTIVE_DIRECTED_EVALUATION",
            "summary": (
                f"SmolLM2-135M R0..R3 FrozenLast_Distill KL: "
                + ", ".join(f"{r[:2]}={rep_results[r]['FrozenLast_Distill']['kl_to_exact_bayes']:.4f}" for r in REPS)
                + f" | CF monotonic R0={100*cf_results['R0_raw_prose_FrozenDistill']['monotonic_ordering_rate']:.1f}% "
                + f"vs R2={100*cf_results['R2_epistemic_typed_FrozenDistill']['monotonic_ordering_rate']:.1f}%."
            ),
        },
        dedup_key="evidence_id",
    )
    print(f"[EA-002B SmolLM2 Eval] Done in {timer.elapsed:.2f}s")
    for rep in REPS:
        zs = rep_results[rep]["ZeroShot"]
        fd = rep_results[rep]["FrozenLast_Distill"]
        print(f"  {rep:20s} ({rep_results[rep]['mean_tokens']:.0f} tok): ZS_KL={zs['kl_to_exact_bayes']:.4f} | FrozenDis_KL={fd['kl_to_exact_bayes']:.4f} Brier={fd['brier']:.4f}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tier0_b", "smollm_b1", "smollm_b2", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("tier0_b", "all"):
        run_stage_tier0_b()
    if args.stage in ("smollm_b1", "all"):
        run_stage_smollm_b("b1")
    if args.stage in ("smollm_b2", "all"):
        run_stage_smollm_b("b2")


if __name__ == "__main__":
    main()
