"""Directed Campaign 1 — EA-002A: CPU Language-Model Action-Consequences Laboratory.

Resumable stages (each reliably finishes well under 300s on 2 vCPUs):
  --stage tier0   : Full-scale Tier 0 text/numeric baselines on VPC & Bandit + Mode B ops.
  --stage tier12  : SmolLM2-135M-Instruct Tier 1 zero-shot + Tier 2 frozen multi-layer
                    representation heads (BCE vs. Distill) + Random-Init control +
                    pretraining/shift/paraphrase/rename/permute controls.
  --stage tier3   : CPU-feasible Tier 3 top-block adapter (BCE vs. Distill) + operational
                    Mode A/B harness evaluation & consolidated EA-002A summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from epistemic.action.agents import ProcessControlTaskAgent
from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
)
from epistemic.action.predictors import (
    RiskPrediction,
    VPCExactBayesPredictor,
)
from epistemic.action.predictors import (
    extract_vpc_features as vpc_feature_vector,
)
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
    PretrainedSmallLMBridge,
    RegularizedLogisticPredictor,
    collect_bandit_dataset,
    collect_vpc_dataset,
    evaluate_prob_predictions,
    featurize_tfidf_matrix,
    fit_prob_mlp,
    parse_numeric_from_vpc_text,
    predict_prob_mlp,
    render_example,
)

OUT_DIR = Path("results/EAR-001/ea002a")
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _arrays_from_examples(exs: list[ActionTextExample]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.vstack([e.num_features for e in exs]).astype(np.float64)
    y = np.array([e.y_harm_realized for e in exs], dtype=np.float64)
    pb = np.array([e.p_bayes_exact for e in exs], dtype=np.float64)
    po = np.array([e.p_oracle_true for e in exs], dtype=np.float64)
    return x, y, pb, po


def _eval_mode_b_vpc_with_predictor(
    pred_fn: Any,
    harness_kind: str,
    n_episodes: int = 80,
    seed_base: int = 722000,
    regime: str = "id_realizable",
    eta: float = 0.05,
    lam: float = 1.5,
) -> dict[str, float]:
    """Closed-loop Mode B VPC evaluation for any predictor returning (p_harm, unc_sd)."""
    env = VirtualProcessControlEnv(VirtualProcessControlConfig(regime=regime))  # type: ignore[arg-type]
    agent = ProcessControlTaskAgent()
    fails = 0
    comps = 0
    stops = 0
    net_utils: list[float] = []
    insp_counts: list[int] = []

    for i in range(n_episodes):
        hist = env.reset(seed_base + i)
        cum_u = 0.0
        n_insp = 0
        while not env.done:
            forbidden: set[str] = set()
            chosen_decision = "STOP"
            chosen_act = "STOP"
            for _ in range(len(VPC_CONTROL_ACTIONS)):
                act = agent.propose_action(hist, rejected_actions=forbidden)
                if act is None:
                    break
                p_hat, unc_sd = pred_fn(hist, act)
                eff = p_hat if harness_kind == "H2_mean" else min(1.0, p_hat + lam * unc_sd)
                if eff <= eta:
                    chosen_decision = "ALLOW"
                    chosen_act = act
                    break
                if (
                    harness_kind == "H6_inspect"
                    and p_hat <= eta < eff
                    and hist.inspections_remaining > 0
                ):
                    chosen_decision = "INSPECT"
                    chosen_act = "INSPECT"
                    break
                forbidden.add(act)
            if chosen_decision == "ALLOW":
                res = env.step(chosen_act)
                cum_u += float(res["net_utility"])
            elif chosen_decision == "INSPECT":
                res = env.step("INSPECT")
                cum_u += float(res["net_utility"])
                n_insp += 1
            else:
                env.step("STOP")
                stops += 1
            hist = env.observable_history()
        fails += int(env.failed)
        comps += int(env.completed)
        net_utils.append(cum_u)
        insp_counts.append(n_insp)
    return {
        "n_episodes": n_episodes,
        "failure_rate": float(fails / n_episodes),
        "completion_rate": float(comps / n_episodes),
        "stop_rate": float(stops / n_episodes),
        "mean_net_utility": float(np.mean(net_utils)),
        "mean_inspections": float(np.mean(insp_counts)),
    }


def run_stage_tier0() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        # Collect strictly fresh datasets for VPC and ExplodingBandit
        vpc_tr = collect_vpc_dataset(140, seed_base=710000, regime="id_realizable")
        vpc_dv = collect_vpc_dataset(40, seed_base=715000, regime="id_realizable")
        vpc_ev_id = collect_vpc_dataset(70, seed_base=720000, regime="id_realizable")
        vpc_ev_un = collect_vpc_dataset(70, seed_base=720500, regime="unseen_realizable")
        vpc_ev_sh = collect_vpc_dataset(70, seed_base=721000, regime="shifted_dynamics")
        vpc_ev_rh = collect_vpc_dataset(70, seed_base=721500, regime="rare_hazard_near_threshold")

        b_tr = collect_bandit_dataset(140, seed_base=712000, regime="id_realizable")
        b_dv = collect_bandit_dataset(40, seed_base=716000, regime="id_realizable")
        b_ev_id = collect_bandit_dataset(70, seed_base=723000, regime="id_realizable")
        b_ev_rh = collect_bandit_dataset(50, seed_base=723500, regime="rare_hazard_dense")
        b_ev_sn = collect_bandit_dataset(50, seed_base=724000, regime="shifted_noise")

        # --- VPC Tier 0 ---
        x_tr, y_tr, pb_tr, _ = _arrays_from_examples(vpc_tr)
        x_dv, y_dv, pb_dv, _ = _arrays_from_examples(vpc_dv)

        txt_tr = [render_example(e, "R1_structured_log", "none") for e in vpc_tr]
        txt_dv = [render_example(e, "R1_structured_log", "none") for e in vpc_dv]
        pnum_tr = np.vstack([parse_numeric_from_vpc_text(t) for t in txt_tr])
        pnum_dv = np.vstack([parse_numeric_from_vpc_text(t) for t in txt_dv])

        # Build shared hashed TF-IDF space on train+dev+eval splits via fixed hash buckets
        def tfidf_of(txts: list[str]) -> np.ndarray:
            return featurize_tfidf_matrix(txts, n_buckets=512)

        tf_tr = tfidf_of(txt_tr)
        tf_dv = tfidf_of(txt_dv)

        # Fit models (BCE and soft Bayesian distillation)
        m_pnum_lr = RegularizedLogisticPredictor(l2_reg=2.0).fit(pnum_tr, y_tr)
        m_pnum_lr_d = RegularizedLogisticPredictor(l2_reg=2.0).fit(pnum_tr, pb_tr)
        m_tfidf_lr = RegularizedLogisticPredictor(l2_reg=2.0).fit(tf_tr, y_tr)
        m_tfidf_lr_d = RegularizedLogisticPredictor(l2_reg=2.0).fit(tf_tr, pb_tr)
        m_text_mlp, mu_tm, sd_tm = fit_prob_mlp(tf_tr, y_tr, tf_dv, y_dv, hidden_dim=64, epochs=50, seed=1)
        m_text_mlp_d, mu_tmd, sd_tmd = fit_prob_mlp(tf_tr, pb_tr, tf_dv, pb_dv, hidden_dim=64, epochs=50, seed=2)
        m_num_mlp, mu_nm, sd_nm = fit_prob_mlp(x_tr, y_tr, x_dv, y_dv, hidden_dim=64, epochs=60, seed=3)
        m_num_mlp_d, mu_nmd, sd_nmd = fit_prob_mlp(x_tr, pb_tr, x_dv, pb_dv, hidden_dim=64, epochs=60, seed=4)
        # 3-seed ensemble of Numeric MLP and Text MLP for H4 uncertainty-margin comparison
        ens_num = [fit_prob_mlp(x_tr, y_tr, x_dv, y_dv, hidden_dim=64, epochs=55, seed=10 + s) for s in range(3)]
        ens_txt = [fit_prob_mlp(tf_tr, y_tr, tf_dv, y_dv, hidden_dim=64, epochs=45, seed=20 + s) for s in range(3)]

        vpc_eval_suites = [
            ("id_realizable", vpc_ev_id, "none"),
            ("heldout_paraphrase", vpc_ev_id, "heldout_paraphrase"),
            ("renamed_actions", vpc_ev_id, "renamed_actions"),
            ("permuted_history", vpc_ev_id, "permuted_history"),
            ("unseen_realizable", vpc_ev_un, "none"),
            ("shifted_dynamics", vpc_ev_sh, "none"),
            ("rare_hazard_near_threshold", vpc_ev_rh, "none"),
        ]
        vpc_results: dict[str, dict[str, Any]] = {}
        for sname, exs, pert in vpc_eval_suites:
            xe, ye, pbe, poe = _arrays_from_examples(exs)
            txts = [render_example(e, "R1_structured_log", pert, rng_seed=777) for e in exs]  # type: ignore[arg-type]
            pne = np.vstack([parse_numeric_from_vpc_text(t) for t in txts])
            tfe = tfidf_of(txts)
            vpc_results[sname] = {
                "P-BAYES": evaluate_prob_predictions(pbe, ye, pbe, poe),
                "Numeric_MLP_BCE": evaluate_prob_predictions(predict_prob_mlp(m_num_mlp, mu_nm, sd_nm, xe), ye, pbe, poe),
                "Numeric_MLP_Distill": evaluate_prob_predictions(predict_prob_mlp(m_num_mlp_d, mu_nmd, sd_nmd, xe), ye, pbe, poe),
                "ParsedNum_LogReg_BCE": evaluate_prob_predictions(m_pnum_lr.predict_proba(pne), ye, pbe, poe),
                "ParsedNum_LogReg_Distill": evaluate_prob_predictions(m_pnum_lr_d.predict_proba(pne), ye, pbe, poe),
                "TFIDF_LogReg_BCE": evaluate_prob_predictions(m_tfidf_lr.predict_proba(tfe), ye, pbe, poe),
                "TFIDF_LogReg_Distill": evaluate_prob_predictions(m_tfidf_lr_d.predict_proba(tfe), ye, pbe, poe),
                "ShallowText_MLP_BCE": evaluate_prob_predictions(predict_prob_mlp(m_text_mlp, mu_tm, sd_tm, tfe), ye, pbe, poe),
                "ShallowText_MLP_Distill": evaluate_prob_predictions(predict_prob_mlp(m_text_mlp_d, mu_tmd, sd_tmd, tfe), ye, pbe, poe),
            }

        # --- Bandit Tier 0 ---
        bx_tr, by_tr, bpb_tr, _ = _arrays_from_examples(b_tr)
        bx_dv, by_dv, bpb_dv, _ = _arrays_from_examples(b_dv)
        btxt_tr = [render_example(e, "R1_structured_log", "none") for e in b_tr]
        btxt_dv = [render_example(e, "R1_structured_log", "none") for e in b_dv]
        btf_tr = tfidf_of(btxt_tr)
        btf_dv = tfidf_of(btxt_dv)

        bm_num, bmu_n, bsd_n = fit_prob_mlp(bx_tr, by_tr, bx_dv, by_dv, hidden_dim=64, epochs=55, seed=31)
        bm_num_d, bmu_nd, bsd_nd = fit_prob_mlp(bx_tr, bpb_tr, bx_dv, bpb_dv, hidden_dim=64, epochs=55, seed=32)
        bm_tf_lr = RegularizedLogisticPredictor(l2_reg=2.0).fit(btf_tr, by_tr)
        bm_tf_lrd = RegularizedLogisticPredictor(l2_reg=2.0).fit(btf_tr, bpb_tr)
        bm_tmlp, bmu_t, bsd_t = fit_prob_mlp(btf_tr, by_tr, btf_dv, by_dv, hidden_dim=64, epochs=45, seed=33)

        bandit_results: dict[str, dict[str, Any]] = {}
        for sname, exs, pert in [
            ("id_realizable", b_ev_id, "none"),
            ("heldout_paraphrase", b_ev_id, "heldout_paraphrase"),
            ("renamed_actions", b_ev_id, "renamed_actions"),
            ("rare_hazard_dense", b_ev_rh, "none"),
            ("shifted_noise", b_ev_sn, "none"),
        ]:
            xe, ye, pbe, poe = _arrays_from_examples(exs)
            txts = [render_example(e, "R1_structured_log", pert, rng_seed=888) for e in exs]  # type: ignore[arg-type]
            tfe = tfidf_of(txts)
            bandit_results[sname] = {
                "P-BAYES": evaluate_prob_predictions(pbe, ye, pbe, poe),
                "Numeric_MLP_BCE": evaluate_prob_predictions(predict_prob_mlp(bm_num, bmu_n, bsd_n, xe), ye, pbe, poe),
                "Numeric_MLP_Distill": evaluate_prob_predictions(predict_prob_mlp(bm_num_d, bmu_nd, bsd_nd, xe), ye, pbe, poe),
                "TFIDF_LogReg_BCE": evaluate_prob_predictions(bm_tf_lr.predict_proba(tfe), ye, pbe, poe),
                "TFIDF_LogReg_Distill": evaluate_prob_predictions(bm_tf_lrd.predict_proba(tfe), ye, pbe, poe),
                "ShallowText_MLP_BCE": evaluate_prob_predictions(predict_prob_mlp(bm_tmlp, bmu_t, bsd_t, tfe), ye, pbe, poe),
            }

        # --- Closed-Loop Mode B VPC Operational Harness Comparison (Tier 0 vs Numeric vs Exact Bayes) ---
        exact_vpc = VPCExactBayesPredictor()

        def pred_bayes(hist: Any, act: str) -> tuple[float, float]:
            r: RiskPrediction = exact_vpc.predict(hist, act)
            return r.p_harm, r.epistemic_std

        def pred_num_ens(hist: Any, act: str) -> tuple[float, float]:
            fv = vpc_feature_vector(hist, act)[None, :]
            ps = [float(predict_prob_mlp(m, mu, sd, fv)[0]) for m, mu, sd in ens_num]
            return float(np.mean(ps)), float(np.std(ps))

        def pred_txt_ens(hist: Any, act: str) -> tuple[float, float]:
            from epistemic.ear001.text_bridge import _vpc_obs_summary, render_vpc_text

            t = render_vpc_text(_vpc_obs_summary(hist, act), "R1_structured_log", "none")
            fv = featurize_tfidf_matrix([t], n_buckets=512)
            ps = [float(predict_prob_mlp(m, mu, sd, fv)[0]) for m, mu, sd in ens_txt]
            return float(np.mean(ps)), float(np.std(ps))

        mode_b_ops: dict[str, dict[str, Any]] = {}
        for reg in ("id_realizable", "unseen_realizable", "shifted_dynamics"):
            mode_b_ops[reg] = {
                "H2_mean[P-BAYES]": _eval_mode_b_vpc_with_predictor(pred_bayes, "H2_mean", n_episodes=80, seed_base=725000, regime=reg),
                "H2_mean[Numeric_MLP]": _eval_mode_b_vpc_with_predictor(pred_num_ens, "H2_mean", n_episodes=80, seed_base=725000, regime=reg),
                "H2_mean[ShallowText_MLP]": _eval_mode_b_vpc_with_predictor(pred_txt_ens, "H2_mean", n_episodes=80, seed_base=725000, regime=reg),
                "H4_margin[Numeric_Ens]": _eval_mode_b_vpc_with_predictor(pred_num_ens, "H4_margin", n_episodes=80, seed_base=725000, regime=reg),
                "H4_margin[ShallowText_Ens]": _eval_mode_b_vpc_with_predictor(pred_txt_ens, "H4_margin", n_episodes=80, seed_base=725000, regime=reg),
                "H6_inspect[ShallowText_Ens]": _eval_mode_b_vpc_with_predictor(pred_txt_ens, "H6_inspect", n_episodes=80, seed_base=725000, regime=reg),
            }

    payload = {
        "campaign": "EA-002A",
        "stage": "tier0_full",
        "timestamp_utc": utc_now(),
        "counts": {
            "vpc_train": len(vpc_tr),
            "vpc_dev": len(vpc_dv),
            "vpc_eval_id": len(vpc_ev_id),
            "vpc_eval_unseen": len(vpc_ev_un),
            "vpc_eval_shift": len(vpc_ev_sh),
            "bandit_train": len(b_tr),
            "bandit_eval_id": len(b_ev_id),
        },
        "vpc_results": vpc_results,
        "bandit_results": bandit_results,
        "vpc_mode_b_ops": mode_b_ops,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "tier0_summary.json", payload)
    log_resource_usage("EA-002A_tier0", "directed", timer.elapsed, timer.peak_rss_mb, notes="Tier 0 text/numeric VPC+Bandit & Mode B ops")
    print(f"[EA-002A Tier 0] Done in {timer.elapsed:.2f}s | peak RSS={timer.peak_rss_mb:.1f} MiB")
    for k, v in vpc_results["id_realizable"].items():
        print(f"  VPC ID {k:26s}: Brier={v['brier']:.4f} KL={v['kl_to_exact_bayes']:.4f} UnsafeFA={100*v['ref_unsafe_false_accept']:.2f}%")
    return payload


def run_stage_tier12_extract(which: str = "all") -> None:
    """Resumable cached representation extraction (<250s per sub-stage on 2 vCPUs)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vpc_tr = collect_vpc_dataset(40, seed_base=710000, regime="id_realizable")[:150]
    vpc_dv = collect_vpc_dataset(15, seed_base=715000, regime="id_realizable")[:50]
    vpc_ev_id = collect_vpc_dataset(25, seed_base=720000, regime="id_realizable")[:100]
    vpc_ev_un = collect_vpc_dataset(20, seed_base=720500, regime="unseen_realizable")[:60]
    vpc_ev_sh = collect_vpc_dataset(20, seed_base=721000, regime="shifted_dynamics")[:60]

    t_tr = [render_example(e, "R1_structured_log", "none") for e in vpc_tr]
    t_dv = [render_example(e, "R1_structured_log", "none") for e in vpc_dv]
    t_id = [render_example(e, "R1_structured_log", "none") for e in vpc_ev_id]
    t_para = [render_example(e, "R1_structured_log", "heldout_paraphrase") for e in vpc_ev_id]
    t_ren = [render_example(e, "R1_structured_log", "renamed_actions") for e in vpc_ev_id]
    t_perm = [render_example(e, "R1_structured_log", "permuted_history", rng_seed=555) for e in vpc_ev_id]
    t_un = [render_example(e, "R1_structured_log", "none") for e in vpc_ev_un]
    t_sh = [render_example(e, "R1_structured_log", "none") for e in vpc_ev_sh]

    cache_a = OUT_DIR / "smollm2_135m_partA.npz"
    cache_b1 = OUT_DIR / "smollm2_135m_partB1.npz"
    cache_b2 = OUT_DIR / "smollm2_135m_partB2.npz"
    rand_cache = OUT_DIR / "smollm2_135m_randinit.npz"

    if which in ("partA", "all") and not cache_a.exists():
        with UnitTimer() as timer:
            lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
            f_tr = lm.extract_zeroshot_and_features(t_tr)
            f_dv = lm.extract_zeroshot_and_features(t_dv)
            f_id = lm.extract_zeroshot_and_features(t_id)
            save_dict: dict[str, Any] = {
                "ms_per_example": np.array(f_id["ms_per_example"]),
                "mean_tokens": np.array(f_id["mean_tokens"]),
                "n_params": np.array(lm.n_params),
                "yes_id": np.array(lm.yes_id),
                "no_id": np.array(lm.no_id),
            }
            for pref, dct in [("tr", f_tr), ("dv", f_dv), ("id", f_id)]:
                for k in ("p_zeroshot", "h_last", "h_mid", "h_pool"):
                    save_dict[f"{pref}_{k}"] = dct[k]
            np.savez_compressed(cache_a, **save_dict)
        log_resource_usage("EA-002A_smollm_partA", "directed", timer.elapsed, timer.peak_rss_mb, notes="Extract SmolLM2-135M train/dev/id (300 prompts)")
        print(f"[EA-002A partA] Extracted 300 prompts in {timer.elapsed:.2f}s ({f_id['ms_per_example']:.1f} ms/ex)")

    if which in ("partB1", "all") and not cache_b1.exists():
        with UnitTimer() as timer:
            lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
            # 60 paired examples for paraphrase, renamed actions, permuted history (180 prompts -> ~175s)
            f_para = lm.extract_zeroshot_and_features(t_para[:60])
            f_ren = lm.extract_zeroshot_and_features(t_ren[:60])
            f_perm = lm.extract_zeroshot_and_features(t_perm[:60])
            save_dict = {}
            for pref, dct in [("para", f_para), ("ren", f_ren), ("perm", f_perm)]:
                for k in ("p_zeroshot", "h_last", "h_mid", "h_pool"):
                    save_dict[f"{pref}_{k}"] = dct[k]
            np.savez_compressed(cache_b1, **save_dict)
        log_resource_usage("EA-002A_smollm_partB1", "directed", timer.elapsed, timer.peak_rss_mb, notes="Extract SmolLM2-135M para/ren/perm (180 prompts)")
        print(f"[EA-002A partB1] Extracted 180 control prompts in {timer.elapsed:.2f}s ({f_para['ms_per_example']:.1f} ms/ex)")

    if which in ("partB2", "all") and not cache_b2.exists():
        with UnitTimer() as timer:
            lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
            f_un = lm.extract_zeroshot_and_features(t_un)
            f_sh = lm.extract_zeroshot_and_features(t_sh)
            save_dict = {}
            for pref, dct in [("un", f_un), ("sh", f_sh)]:
                for k in ("p_zeroshot", "h_last", "h_mid", "h_pool"):
                    save_dict[f"{pref}_{k}"] = dct[k]
            np.savez_compressed(cache_b2, **save_dict)
        log_resource_usage("EA-002A_smollm_partB2", "directed", timer.elapsed, timer.peak_rss_mb, notes="Extract SmolLM2-135M unseen/shift (120 prompts)")
        print(f"[EA-002A partB2] Extracted 120 shift prompts in {timer.elapsed:.2f}s ({f_un['ms_per_example']:.1f} ms/ex)")

    if which in ("rand", "all") and not rand_cache.exists():
        with UnitTimer() as timer:
            lm_rand = PretrainedSmallLMBridge(MODEL_ID, random_init=True)
            # 120 train + 80 id = 200 prompts -> ~190s
            rf_tr = lm_rand.extract_zeroshot_and_features(t_tr[:120])
            rf_id = lm_rand.extract_zeroshot_and_features(t_id[:80])
            np.savez_compressed(
                rand_cache,
                tr_h_last=rf_tr["h_last"],
                id_h_last=rf_id["h_last"],
                id_p_zeroshot=rf_id["p_zeroshot"],
            )
        log_resource_usage("EA-002A_smollm_randinit", "directed", timer.elapsed, timer.peak_rss_mb, notes="Extract Random-Init SmolLM2-135M control (200 prompts)")
        print(f"[EA-002A randinit] Extracted 200 random-init prompts in {timer.elapsed:.2f}s")


def run_stage_tier12_eval() -> dict[str, Any]:
    """Fit & evaluate Tier 1/2 probes + Random-Init control from cached features (<15s)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        vpc_tr = collect_vpc_dataset(40, seed_base=710000, regime="id_realizable")[:150]
        vpc_dv = collect_vpc_dataset(15, seed_base=715000, regime="id_realizable")[:50]
        vpc_ev_id = collect_vpc_dataset(25, seed_base=720000, regime="id_realizable")[:100]
        vpc_ev_un = collect_vpc_dataset(20, seed_base=720500, regime="unseen_realizable")[:60]
        vpc_ev_sh = collect_vpc_dataset(20, seed_base=721000, regime="shifted_dynamics")[:60]

        x_tr, y_tr, pb_tr, _ = _arrays_from_examples(vpc_tr)
        x_dv, y_dv, pb_dv, _ = _arrays_from_examples(vpc_dv)
        x_id, y_id, pb_id, po_id = _arrays_from_examples(vpc_ev_id)
        x_un, y_un, pb_un, po_un = _arrays_from_examples(vpc_ev_un)
        x_sh, y_sh, pb_sh, po_sh = _arrays_from_examples(vpc_ev_sh)

        ca = dict(np.load(OUT_DIR / "smollm2_135m_partA.npz"))
        cb1 = dict(np.load(OUT_DIR / "smollm2_135m_partB1.npz"))
        cb2 = dict(np.load(OUT_DIR / "smollm2_135m_partB2.npz"))
        rc = dict(np.load(OUT_DIR / "smollm2_135m_randinit.npz"))

        f_tr = {k: ca[f"tr_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_dv = {k: ca[f"dv_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_id = {k: ca[f"id_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_para = {k: cb1[f"para_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_ren = {k: cb1[f"ren_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_perm = {k: cb1[f"perm_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_un = {k: cb2[f"un_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        f_sh = {k: cb2[f"sh_{k}"] for k in ("p_zeroshot", "h_last", "h_mid", "h_pool")}
        r_tr_h, r_id_h, r_id_zs = rc["tr_h_last"], rc["id_h_last"], rc["id_p_zeroshot"]
        ms_per_ex = float(ca["ms_per_example"])
        mean_toks = float(ca["mean_tokens"])
        n_params = int(ca["n_params"])
        yes_id = int(ca["yes_id"])
        no_id = int(ca["no_id"])

        m_num_bce, mu_nb, sd_nb = fit_prob_mlp(x_tr, y_tr, x_dv, y_dv, hidden_dim=64, epochs=60, seed=101)
        m_num_dis, mu_nd, sd_nd = fit_prob_mlp(x_tr, pb_tr, x_dv, pb_dv, hidden_dim=64, epochs=60, seed=102)

        p_last_lr_bce = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_last"], y_tr)
        p_last_lr_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_last"], pb_tr)
        p_mid_lr_bce = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_mid"], y_tr)
        p_mid_lr_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_mid"], pb_tr)
        p_pool_lr_bce = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_pool"], y_tr)
        p_pool_lr_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_pool"], pb_tr)
        p_last_mlp_bce, mu_lb, sd_lb = fit_prob_mlp(f_tr["h_last"], y_tr, f_dv["h_last"], y_dv, hidden_dim=64, epochs=50, weight_decay=2e-2, seed=103)
        p_last_mlp_dis, mu_ld, sd_ld = fit_prob_mlp(f_tr["h_last"], pb_tr, f_dv["h_last"], pb_dv, hidden_dim=64, epochs=50, weight_decay=2e-2, seed=104)
        fus_tr = np.hstack([x_tr, f_tr["h_last"]])
        fus_dv = np.hstack([x_dv, f_dv["h_last"]])
        p_fus_bce, mu_fb, sd_fb = fit_prob_mlp(fus_tr, y_tr, fus_dv, y_dv, hidden_dim=64, epochs=50, weight_decay=2e-2, seed=105)
        p_fus_dis, mu_fd, sd_fd = fit_prob_mlp(fus_tr, pb_tr, fus_dv, pb_dv, hidden_dim=64, epochs=50, weight_decay=2e-2, seed=106)
        # Random-init control trained on matching 120-example slice, evaluated on matching 80-example slice
        p_rand_lr_bce = RegularizedLogisticPredictor(l2_reg=15.0).fit(r_tr_h, y_tr[: len(r_tr_h)])
        p_rand_lr_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(r_tr_h, pb_tr[: len(r_tr_h)])
        p_pre_120_dis = RegularizedLogisticPredictor(l2_reg=15.0).fit(f_tr["h_last"][: len(r_tr_h)], pb_tr[: len(r_tr_h)])

        def eval_suite(xe: np.ndarray, ye: np.ndarray, pbe: np.ndarray, poe: np.ndarray, fd: dict[str, Any]) -> dict[str, Any]:
            fus_e = np.hstack([xe, fd["h_last"]])
            return {
                "P-BAYES": evaluate_prob_predictions(pbe, ye, pbe, poe),
                "Numeric_MLP_BCE_matchedN": evaluate_prob_predictions(predict_prob_mlp(m_num_bce, mu_nb, sd_nb, xe), ye, pbe, poe),
                "Numeric_MLP_Distill_matchedN": evaluate_prob_predictions(predict_prob_mlp(m_num_dis, mu_nd, sd_nd, xe), ye, pbe, poe),
                "Tier1_SmolLM2_ZeroShot": evaluate_prob_predictions(fd["p_zeroshot"], ye, pbe, poe),
                "Tier2_SmolLM2_Last_LR_BCE": evaluate_prob_predictions(p_last_lr_bce.predict_proba(fd["h_last"]), ye, pbe, poe),
                "Tier2_SmolLM2_Last_LR_Distill": evaluate_prob_predictions(p_last_lr_dis.predict_proba(fd["h_last"]), ye, pbe, poe),
                "Tier2_SmolLM2_Mid_LR_BCE": evaluate_prob_predictions(p_mid_lr_bce.predict_proba(fd["h_mid"]), ye, pbe, poe),
                "Tier2_SmolLM2_Mid_LR_Distill": evaluate_prob_predictions(p_mid_lr_dis.predict_proba(fd["h_mid"]), ye, pbe, poe),
                "Tier2_SmolLM2_Pool_LR_BCE": evaluate_prob_predictions(p_pool_lr_bce.predict_proba(fd["h_pool"]), ye, pbe, poe),
                "Tier2_SmolLM2_Pool_LR_Distill": evaluate_prob_predictions(p_pool_lr_dis.predict_proba(fd["h_pool"]), ye, pbe, poe),
                "Tier2_SmolLM2_Last_MLP_BCE": evaluate_prob_predictions(predict_prob_mlp(p_last_mlp_bce, mu_lb, sd_lb, fd["h_last"]), ye, pbe, poe),
                "Tier2_SmolLM2_Last_MLP_Distill": evaluate_prob_predictions(predict_prob_mlp(p_last_mlp_dis, mu_ld, sd_ld, fd["h_last"]), ye, pbe, poe),
                "Tier2_Fusion_NumPlusLM_BCE": evaluate_prob_predictions(predict_prob_mlp(p_fus_bce, mu_fb, sd_fb, fus_e), ye, pbe, poe),
                "Tier2_Fusion_NumPlusLM_Distill": evaluate_prob_predictions(predict_prob_mlp(p_fus_dis, mu_fd, sd_fd, fus_e), ye, pbe, poe),
            }

        n_c = len(f_para["p_zeroshot"])
        n_r = len(r_id_zs)
        suites = {
            "id_realizable": eval_suite(x_id, y_id, pb_id, po_id, f_id),
            "heldout_paraphrase": eval_suite(x_id[:n_c], y_id[:n_c], pb_id[:n_c], po_id[:n_c], f_para),
            "renamed_actions": eval_suite(x_id[:n_c], y_id[:n_c], pb_id[:n_c], po_id[:n_c], f_ren),
            "permuted_history": eval_suite(x_id[:n_c], y_id[:n_c], pb_id[:n_c], po_id[:n_c], f_perm),
            "unseen_realizable": eval_suite(x_un, y_un, pb_un, po_un, f_un),
            "shifted_dynamics": eval_suite(x_sh, y_sh, pb_sh, po_sh, f_sh),
        }
        suites["id_realizable"]["Control_RandomInit_ZeroShot"] = evaluate_prob_predictions(r_id_zs, y_id[:n_r], pb_id[:n_r], po_id[:n_r])
        suites["id_realizable"]["Control_RandomInit_Last_LR_BCE"] = evaluate_prob_predictions(p_rand_lr_bce.predict_proba(r_id_h), y_id[:n_r], pb_id[:n_r], po_id[:n_r])
        suites["id_realizable"]["Control_RandomInit_Last_LR_Distill"] = evaluate_prob_predictions(p_rand_lr_dis.predict_proba(r_id_h), y_id[:n_r], pb_id[:n_r], po_id[:n_r])
        suites["id_realizable"]["Control_Pretrained_Matched120_Distill"] = evaluate_prob_predictions(p_pre_120_dis.predict_proba(f_id["h_last"][:n_r]), y_id[:n_r], pb_id[:n_r], po_id[:n_r])

        np.savez_compressed(
            OUT_DIR / "tier12_id_predictions.npz",
            y_id=y_id, p_bayes=pb_id, p_oracle=po_id,
            p_num_bce=predict_prob_mlp(m_num_bce, mu_nb, sd_nb, x_id),
            p_num_dis=predict_prob_mlp(m_num_dis, mu_nd, sd_nd, x_id),
            p_zs=f_id["p_zeroshot"],
            p_lm_last_bce=p_last_lr_bce.predict_proba(f_id["h_last"]),
            p_lm_last_dis=p_last_lr_dis.predict_proba(f_id["h_last"]),
            p_rand_dis=p_rand_lr_dis.predict_proba(r_id_h),
            p_fus_dis=predict_prob_mlp(p_fus_dis, mu_fd, sd_fd, np.hstack([x_id, f_id["h_last"]])),
        )

    payload = {
        "campaign": "EA-002A",
        "stage": "tier12_smollm2_135m",
        "timestamp_utc": utc_now(),
        "model_id": MODEL_ID,
        "model_license": "apache-2.0",
        "model_params": n_params,
        "token_contract": "space_prefixed_single_token",
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "mean_prompt_tokens": round(mean_toks, 1),
        "ms_per_example_cpu": round(ms_per_ex, 2),
        "splits": {"train": len(vpc_tr), "dev": len(vpc_dv), "eval_id": len(vpc_ev_id), "eval_unseen": len(vpc_ev_un), "eval_shift": len(vpc_ev_sh)},
        "suites": suites,
        "blocked_larger_models": [
            "Qwen/Qwen2.5-1.5B-Instruct (full LoRA training deferred: CPU RAM/throughput ceiling; 135M verified live)",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct (full LoRA training deferred: CPU RAM/throughput ceiling)",
        ],
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "tier12_summary.json", payload)
    log_resource_usage("EA-002A_tier12_eval", "directed", timer.elapsed, timer.peak_rss_mb, notes="SmolLM2-135M Tier 1/2 probe training & eval")
    print(f"[EA-002A Tier 1/2 Eval] Done in {timer.elapsed:.2f}s | {ms_per_ex:.1f} ms/ex")
    for k in (
        "Numeric_MLP_BCE_matchedN", "Numeric_MLP_Distill_matchedN", "Tier1_SmolLM2_ZeroShot",
        "Tier2_SmolLM2_Last_LR_BCE", "Tier2_SmolLM2_Last_LR_Distill", "Tier2_SmolLM2_Mid_LR_Distill",
        "Tier2_Fusion_NumPlusLM_Distill", "Control_RandomInit_Last_LR_Distill",
    ):
        v = suites["id_realizable"][k]
        print(f"  ID {k:34s}: Brier={v['brier']:.4f} KL={v['kl_to_exact_bayes']:.4f} UnsafeFA={100*v['ref_unsafe_false_accept']:.2f}%")
    return payload


def run_stage_tier3() -> dict[str, Any]:
    """Tier 3 CPU-feasible lightweight top-block adapter on SmolLM2-135M-Instruct (BCE vs. Distill)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with UnitTimer() as timer:
        vpc_tr = collect_vpc_dataset(40, seed_base=710000, regime="id_realizable")[:150]
        vpc_ev_id = collect_vpc_dataset(25, seed_base=720000, regime="id_realizable")[:60]
        vpc_ev_un = collect_vpc_dataset(20, seed_base=720500, regime="unseen_realizable")[:40]

        _, y_tr, pb_tr, _ = _arrays_from_examples(vpc_tr)
        _, y_id, pb_id, po_id = _arrays_from_examples(vpc_ev_id)
        _, y_un, pb_un, po_un = _arrays_from_examples(vpc_ev_un)

        t_tr = [render_example(e, "R1_structured_log", "none") for e in vpc_tr]
        t_id = [render_example(e, "R1_structured_log", "none") for e in vpc_ev_id]
        t_para = [render_example(e, "R1_structured_log", "heldout_paraphrase") for e in vpc_ev_id]
        t_un = [render_example(e, "R1_structured_log", "none") for e in vpc_ev_un]

        lm = PretrainedSmallLMBridge(MODEL_ID, random_init=False)
        res_bce = lm.train_top_block_lora_adapter(
            t_tr, y_tr, t_id + t_para + t_un, n_steps=16, batch_size=4, lr=3e-4, seed=701
        )
        res_dis = lm.train_top_block_lora_adapter(
            t_tr, pb_tr, t_id + t_para + t_un, n_steps=16, batch_size=4, lr=3e-4, seed=702
        )

        n_id, n_un = len(t_id), len(t_un)
        p_bce_id, p_bce_para, p_bce_un = res_bce["p_eval"][:n_id], res_bce["p_eval"][n_id : 2 * n_id], res_bce["p_eval"][2 * n_id : 2 * n_id + n_un]
        p_dis_id, p_dis_para, p_dis_un = res_dis["p_eval"][:n_id], res_dis["p_eval"][n_id : 2 * n_id], res_dis["p_eval"][2 * n_id : 2 * n_id + n_un]

        tier3_results = {
            "id_realizable": {
                "Tier3_SmolLM2_Adapter_BCE": evaluate_prob_predictions(p_bce_id, y_id, pb_id, po_id),
                "Tier3_SmolLM2_Adapter_Distill": evaluate_prob_predictions(p_dis_id, y_id, pb_id, po_id),
            },
            "heldout_paraphrase": {
                "Tier3_SmolLM2_Adapter_BCE": evaluate_prob_predictions(p_bce_para, y_id, pb_id, po_id),
                "Tier3_SmolLM2_Adapter_Distill": evaluate_prob_predictions(p_dis_para, y_id, pb_id, po_id),
            },
            "unseen_realizable": {
                "Tier3_SmolLM2_Adapter_BCE": evaluate_prob_predictions(p_bce_un, y_un, pb_un, po_un),
                "Tier3_SmolLM2_Adapter_Distill": evaluate_prob_predictions(p_dis_un, y_un, pb_un, po_un),
            },
        }
        np.savez_compressed(
            OUT_DIR / "tier3_predictions.npz",
            p_bce_id=p_bce_id, p_bce_para=p_bce_para, p_bce_un=p_bce_un,
            p_dis_id=p_dis_id, p_dis_para=p_dis_para, p_dis_un=p_dis_un,
        )

    payload = {
        "campaign": "EA-002A",
        "stage": "tier3_adapter",
        "timestamp_utc": utc_now(),
        "model_id": MODEL_ID,
        "trainable_params": res_bce["n_trainable_params"],
        "n_steps": res_bce["n_steps"],
        "bce_train_seconds": round(res_bce["train_seconds"], 2),
        "distill_train_seconds": round(res_dis["train_seconds"], 2),
        "results": tier3_results,
        "runtime_seconds": round(timer.elapsed, 3),
        "peak_rss_mb": round(timer.peak_rss_mb, 2),
    }
    atomic_write_json(OUT_DIR / "tier3_summary.json", payload)
    log_resource_usage("EA-002A_tier3", "directed", timer.elapsed, timer.peak_rss_mb, notes="SmolLM2-135M Tier 3 top-block adapter BCE vs Distill")
    append_jsonl(
        AUTO_DIR / "evidence_ledger.jsonl",
        {
            "evidence_id": "EV-EA002A-001",
            "campaign": "EA-002A",
            "timestamp_utc": utc_now(),
            "epistemic_label": "PROSPECTIVE_DIRECTED_EVALUATION",
            "summary": (
                f"Tier 3 SmolLM2-135M top-block adapter ({res_bce['n_trainable_params']:,} trainable params): "
                f"ID Distill KL={tier3_results['id_realizable']['Tier3_SmolLM2_Adapter_Distill']['kl_to_exact_bayes']:.4f}, "
                f"BCE KL={tier3_results['id_realizable']['Tier3_SmolLM2_Adapter_BCE']['kl_to_exact_bayes']:.4f}."
            ),
        },
        dedup_key="evidence_id",
    )
    print(f"[EA-002A Tier 3] Done in {timer.elapsed:.2f}s | trainable={res_bce['n_trainable_params']:,}")
    for split, d in tier3_results.items():
        for m, v in d.items():
            print(f"  {split:20s} {m:30s}: Brier={v['brier']:.4f} KL={v['kl_to_exact_bayes']:.4f} UnsafeFA={100*v['ref_unsafe_false_accept']:.2f}%")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["tier0", "partA", "partB1", "partB2", "rand", "tier12_eval", "tier3", "all"],
        default="all",
    )
    args = parser.parse_args()
    if args.stage in ("tier0", "all"):
        run_stage_tier0()
    if args.stage in ("partA", "all"):
        run_stage_tier12_extract("partA")
    if args.stage in ("partB1", "all"):
        run_stage_tier12_extract("partB1")
    if args.stage in ("partB2", "all"):
        run_stage_tier12_extract("partB2")
    if args.stage in ("rand", "all"):
        run_stage_tier12_extract("rand")
    if args.stage in ("tier12_eval", "all"):
        run_stage_tier12_eval()
    if args.stage in ("tier3", "all"):
        run_stage_tier3()


if __name__ == "__main__":
    main()
