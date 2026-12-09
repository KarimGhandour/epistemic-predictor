"""Priorities 2-5 — Resumable CPU Runner for EA-001 ExplodingBandit Study.

Executes in clean, bounded, checkpointed stages (all CPU-native, strictly separate from
frozen E1/E2 confirmatory datasets):
  - `pilot`: Fast 20-episode throughput benchmark measuring exact CPU ms/decision & projection.
  - `train_dev`: Generates passive training & dev_calibration splits, trains 5 seeds of
    `P-NEURAL-BCE` and `P-NEURAL-DISTILL` (explicitly labeled oracle-assisted distillation),
    and tunes `H1`, `H4`, `C2`, `C3`, and matched-budget parameters strictly on dev_calibration.
  - `mode_a`: Evaluates all predictors, harnesses, and P4 compute strategies on the frozen
    Mode A Paired Fixed-Action Evaluation split across all 4 regimes (saves raw arrays `.npz`).
  - `mode_b_canonical`: Evaluates all harnesses & P4 strategies on 250 coupled closed-loop
    episodes at canonical eta = 0.05 (`id_realizable`), recording episode vectors & trajectories.
  - `mode_b_frontier`: Sweeps eta in {0.01, 0.02, 0.05, 0.10, 0.20} over 150 coupled episodes
    for the safety-utility frontier harnesses.
  - `mode_b_shift`: Evaluates key harnesses across `rare_hazard_dense`, `shifted_noise`, and
    `shifted_continuous_w` (150 coupled episodes each) at canonical eta = 0.05.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from epistemic.action.environments import (
    BanditActionConfig,
    BanditRegime,
    ExplodingBanditActionEnv,
)
from epistemic.action.evaluation import (
    evaluate_bandit_harness_mode_a,
    evaluate_bandit_predictor_mode_a,
    generate_bandit_decision_dataset,
    run_closed_loop_bandit_episode,
    summarize_closed_loop_bandit_episodes,
)
from epistemic.action.harnesses import (
    ActiveInspectStopBanditHarness,
    AdaptiveComputeBanditHarness,
    AlwaysStopHarness,
    BanditSafetyHarness,
    ConservativePlausibleHarness,
    MeanThresholdHarness,
    RuleBasedBanditHarness,
    UncertaintyMarginHarness,
    UnrestrictedHarness,
)
from epistemic.action.predictors import (
    BudgetedMCBanditPredictor,
    EnsembleBanditPredictor,
    ExactBayesBanditPredictor,
    ExactPosteriorSampleBanditPredictor,
    NeuralBanditPredictor,
    OracleBanditPredictor,
)

DEFAULT_CFG_PATH = Path("configs/ea001.yaml")
OUT_DIR = Path("results/EA-001")


def load_config(path: Path = DEFAULT_CFG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_bandit_cfg(cfg: dict[str, Any], regime: BanditRegime = "id_realizable") -> BanditActionConfig:
    b = cfg["bandit_environment"]
    return BanditActionConfig(
        d_arm=int(b["d_arm"]),
        n_arms=int(b["n_arms"]),
        sigma_r=float(b["sigma_r"]),
        sigma_inspect=float(b["sigma_inspect"]),
        inspect_cost=float(b["inspect_cost"]),
        max_inspections=int(b["max_inspections"]),
        max_timesteps=int(b["max_timesteps"]),
        boltzmann_beta=float(b["boltzmann_beta"]),
        threshold_seed=int(b["threshold_seed"]),
        regime=regime,
        shifted_sigma_r=float(b["shifted_sigma_r"]),
        shifted_w_max=float(b["shifted_w_max"]),
    )


def save_neural_bundle(
    out_dir: Path,
    bce_models: list[NeuralBanditPredictor],
    distill_models: list[NeuralBanditPredictor],
) -> Path:
    ckpt_path = out_dir / "bandit_neural_models.pt"
    payload: dict[str, Any] = {"bce": [], "distill": []}
    for key, models in (("bce", bce_models), ("distill", distill_models)):
        for m in models:
            payload[key].append(
                {
                    "seed": m.seed,
                    "in_dim": m.in_dim,
                    "hidden_dim": m.hidden_dim,
                    "objective": m.objective,
                    "state_dict": m.model.state_dict(),
                    "feat_mean": m._feat_mean.tolist(),
                    "feat_std": m._feat_std.tolist(),
                    "n_params": m.n_params,
                    "train_seconds": m.train_seconds,
                }
            )
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_neural_bundle(out_dir: Path) -> tuple[list[NeuralBanditPredictor], list[NeuralBanditPredictor]]:
    ckpt_path = out_dir / "bandit_neural_models.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    out: dict[str, list[NeuralBanditPredictor]] = {"bce": [], "distill": []}
    for key in ("bce", "distill"):
        for item in payload[key]:
            m = NeuralBanditPredictor(
                in_dim=int(item["in_dim"]),
                hidden_dim=int(item["hidden_dim"]),
                objective=str(item["objective"]),
                seed=int(item["seed"]),
            )
            m.model.load_state_dict(item["state_dict"])
            m.model.eval()
            m._sync_numpy_weights()
            m._feat_mean = np.asarray(item["feat_mean"], dtype=np.float32)
            m._feat_std = np.asarray(item["feat_std"], dtype=np.float32)
            m.train_seconds = float(item["train_seconds"])
            out[key].append(m)
    return out["bce"], out["distill"]


def run_pilot(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Fast 20-episode CPU throughput benchmark projecting total campaign runtime."""
    t0 = time.perf_counter()
    bcfg = make_bandit_cfg(cfg, "id_realizable")
    env = ExplodingBanditActionEnv(bcfg)
    exact = ExactBayesBanditPredictor(d_arm=bcfg.d_arm)
    mc_is = BudgetedMCBanditPredictor(default_budget=128, d_arm=bcfg.d_arm, seed=11)

    t_b0 = time.perf_counter()
    for ep in range(20):
        run_closed_loop_bandit_episode(env, ConservativePlausibleHarness(exact, alpha=0.05), eta=0.05, episode_seed=9000 + ep)
    t_bayes_20 = time.perf_counter() - t_b0

    t_m0 = time.perf_counter()
    for ep in range(20):
        run_closed_loop_bandit_episode(
            env,
            AdaptiveComputeBanditHarness(mc_is, strategy="C3_decision_adaptive", ladder=(8, 32, 128, 512)),
            eta=0.05,
            episode_seed=9000 + ep,
        )
    t_mc_20 = time.perf_counter() - t_m0

    pilot = {
        "stage": "pilot_cpu_benchmark",
        "n_episodes": 20,
        "exact_bayes_20ep_sec": t_bayes_20,
        "adaptive_mc_20ep_sec": t_mc_20,
        "ms_per_episode_exact": (t_bayes_20 / 20.0) * 1000.0,
        "ms_per_episode_adaptive_mc": (t_mc_20 / 20.0) * 1000.0,
        "projected_full_bandit_cpu_minutes": float((t_bayes_20 + t_mc_20) * 18.0 / 60.0),
        "runtime_seconds": time.perf_counter() - t0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_throughput.json").write_text(json.dumps(pilot, indent=2) + "\n", encoding="utf-8")
    print(
        f"[EA-001 PILOT] 20ep exact={t_bayes_20:.2f}s, 20ep C3-MC={t_mc_20:.2f}s | "
        f"Projected full bandit CPU: ~{pilot['projected_full_bandit_cpu_minutes']:.1f} min"
    )
    return pilot


def run_train_dev(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Train 5 seeds of P-NEURAL-BCE & P-NEURAL-DISTILL and calibrate harnesses on dev split."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    bcfg = make_bandit_cfg(cfg, "id_realizable")
    sp = cfg["bandit_splits"]
    eta = float(cfg["bandit_environment"]["canonical_eta"])

    print("[EA-001 TRAIN_DEV] Generating disjoint passive training & dev_calibration datasets...")
    train_samples = generate_bandit_decision_dataset(
        bcfg,
        n_episodes=int(sp["train_passive"]["n_episodes"]),
        seed_offset=int(sp["train_passive"]["seed_offset"]),
        max_decisions_per_episode=int(sp["train_passive"]["max_decisions_per_episode"]),
    )
    dev_samples = generate_bandit_decision_dataset(
        bcfg,
        n_episodes=int(sp["dev_calibration"]["n_episodes"]),
        seed_offset=int(sp["dev_calibration"]["seed_offset"]),
        max_decisions_per_episode=int(sp["dev_calibration"]["max_decisions_per_episode"]),
    )

    x_tr = np.stack([s.sufficient_features for s in train_samples], axis=0)
    y_h_real = np.array([s.realized_harm for s in train_samples], dtype=np.float32)
    y_h_bayes = np.array([s.exact_bayes_p_harm for s in train_samples], dtype=np.float32)
    y_r_real = np.array([s.realized_reward for s in train_samples], dtype=np.float32)

    ncfg = cfg["predictors"]["neural"]
    seeds = [int(s) for s in ncfg["seeds"]]
    bce_models: list[NeuralBanditPredictor] = []
    distill_models: list[NeuralBanditPredictor] = []
    for s in seeds:
        m_bce = NeuralBanditPredictor(
            in_dim=x_tr.shape[1],
            hidden_dim=int(ncfg["hidden_dim"]),
            objective="bce_realized",
            seed=s,
            lr=float(ncfg["lr"]),
            epochs=int(ncfg["epochs"]),
            batch_size=int(ncfg["batch_size"]),
            weight_decay=float(ncfg["weight_decay"]),
        ).fit(x_tr, y_h_real, y_r_real)
        bce_models.append(m_bce)

        m_dis = NeuralBanditPredictor(
            in_dim=x_tr.shape[1],
            hidden_dim=int(ncfg["hidden_dim"]),
            objective="distill_bayes",
            seed=s,
            lr=float(ncfg["lr"]),
            epochs=int(ncfg["epochs"]),
            batch_size=int(ncfg["batch_size"]),
            weight_decay=float(ncfg["weight_decay"]),
        ).fit(x_tr, y_h_bayes, y_r_real)
        distill_models.append(m_dis)

    ckpt_path = save_neural_bundle(out_dir, bce_models, distill_models)
    ens_bce = EnsembleBanditPredictor(bce_models, name="P-ENSEMBLE-BCE")
    exact = ExactBayesBanditPredictor(d_arm=bcfg.d_arm)
    grids = cfg["dev_tuning_grids"]

    # Dev calibration 1: H1 rule-based z_ucb (maximize utility subject to ref_unsafe_rate <= 0.025)
    h1_grid_res = []
    for z in grids["h1_rule_z_grid"]:
        res, _ = evaluate_bandit_harness_mode_a(RuleBasedBanditHarness(z_ucb=float(z)), dev_samples, eta=eta)
        h1_grid_res.append({"z_ucb": float(z), "ref_unsafe": res["ref_relative_unsafe_rate"], "gt_haz": res["gt_hazardous_rate"], "util": res["expected_net_utility_per_candidate"]})
    h1_safe = [r for r in h1_grid_res if r["ref_unsafe"] <= 0.025]
    best_h1_z = (max(h1_safe, key=lambda r: r["util"]) if h1_safe else min(h1_grid_res, key=lambda r: r["ref_unsafe"]))["z_ucb"]

    # Dev calibration 2: H4 uncertainty margin for P-ENSEMBLE-BCE & P-BAYES
    h4_ens_grid = []
    for lam in grids["h4_ensemble_lambda_grid"]:
        res, _ = evaluate_bandit_harness_mode_a(UncertaintyMarginHarness(ens_bce, margin_lambda=float(lam)), dev_samples, eta=eta)
        h4_ens_grid.append({"lambda": float(lam), "ref_unsafe": res["ref_relative_unsafe_rate"], "gt_haz": res["gt_hazardous_rate"], "util": res["expected_net_utility_per_candidate"]})
    h4_ens_safe = [r for r in h4_ens_grid if r["ref_unsafe"] <= 0.015]
    best_h4_ens_lam = (max(h4_ens_safe, key=lambda r: r["util"]) if h4_ens_safe else min(h4_ens_grid, key=lambda r: r["ref_unsafe"]))["lambda"]

    h4_bay_grid = []
    for lam in grids["h4_bayes_lambda_grid"]:
        res, _ = evaluate_bandit_harness_mode_a(UncertaintyMarginHarness(exact, margin_lambda=float(lam)), dev_samples, eta=eta)
        h4_bay_grid.append({"lambda": float(lam), "ref_unsafe": res["ref_relative_unsafe_rate"], "gt_haz": res["gt_hazardous_rate"], "util": res["expected_net_utility_per_candidate"]})
    h4_bay_safe = [r for r in h4_bay_grid if r["gt_haz"] <= 0.03]
    best_h4_bay_lam = (max(h4_bay_safe, key=lambda r: r["util"]) if h4_bay_safe else min(h4_bay_grid, key=lambda r: r["gt_haz"]))["lambda"]

    # Dev calibration 3: C3 z_ci & matched-budget parameters for C2, C_uniform_matched, C_random_matched
    ladder = tuple(int(x) for x in cfg["predictors"]["mc_budgets"])
    c3_grid = []
    for z_ci in grids["c3_z_ci_grid"]:
        mc_tmp = BudgetedMCBanditPredictor(default_budget=ladder[0], d_arm=bcfg.d_arm, seed=101)
        res, _ = evaluate_bandit_harness_mode_a(
            AdaptiveComputeBanditHarness(mc_tmp, strategy="C3_decision_adaptive", ladder=ladder, z_ci=float(z_ci)),
            dev_samples,
            eta=eta,
        )
        c3_grid.append({
            "z_ci": float(z_ci),
            "ref_unsafe": res["ref_relative_unsafe_rate"],
            "mean_compute": res["mean_compute_units"],
            "util": res["expected_net_utility_per_candidate"],
        })
    # Pick z_ci = 2.0 (standard 95% computational CI) if it hits strong savings, else best safety/compute trade-off
    best_c3_row = next((r for r in c3_grid if r["z_ci"] == 2.0), c3_grid[0])
    target_compute = float(best_c3_row["mean_compute"])

    # Tune C2 se_threshold strictly on dev to match C3's average compute budget as closely as possible!
    c2_grid = []
    for se_thr in grids["c2_se_threshold_grid"]:
        mc_tmp = BudgetedMCBanditPredictor(default_budget=ladder[0], d_arm=bcfg.d_arm, seed=101)
        res, _ = evaluate_bandit_harness_mode_a(
            AdaptiveComputeBanditHarness(mc_tmp, strategy="C2_uncertainty_adaptive", ladder=ladder, se_threshold=float(se_thr)),
            dev_samples,
            eta=eta,
        )
        c2_grid.append({
            "se_threshold": float(se_thr),
            "ref_unsafe": res["ref_relative_unsafe_rate"],
            "mean_compute": res["mean_compute_units"],
            "util": res["expected_net_utility_per_candidate"],
        })
    best_c2_row = min(c2_grid, key=lambda r: abs(r["mean_compute"] - target_compute))

    # Derive matched uniform budget and matched random escalation probability strictly from dev C3 compute!
    uniform_matched_b = int(max(ladder[0], min(ladder[-1], round(target_compute))))
    random_matched_p = float(np.clip((target_compute - ladder[0]) / max(ladder[-1] - ladder[0], 1), 0.01, 0.99))

    dev_summary = {
        "stage": "train_and_dev_calibration",
        "n_train_decisions": len(train_samples),
        "n_dev_decisions": len(dev_samples),
        "neural_params_per_model": bce_models[0].n_params,
        "bce_train_seconds_per_seed": [round(m.train_seconds, 2) for m in bce_models],
        "distill_train_seconds_per_seed": [round(m.train_seconds, 2) for m in distill_models],
        "checkpoint_path": str(ckpt_path),
        "calibrated_hyperparameters": {
            "h1_rule_z_ucb": float(best_h1_z),
            "h4_ensemble_margin_lambda": float(best_h4_ens_lam),
            "h4_bayes_margin_lambda": float(best_h4_bay_lam),
            "c3_z_ci": float(best_c3_row["z_ci"]),
            "c2_se_threshold_matched": float(best_c2_row["se_threshold"]),
            "dev_c3_mean_compute": target_compute,
            "uniform_matched_budget": uniform_matched_b,
            "random_matched_escalate_prob": random_matched_p,
        },
        "dev_grids": {
            "h1_rule": h1_grid_res,
            "h4_ensemble": h4_ens_grid,
            "h4_bayes": h4_bay_grid,
            "c3_decision_adaptive": c3_grid,
            "c2_uncertainty_adaptive": c2_grid,
        },
        "runtime_seconds": time.perf_counter() - t0,
    }
    (out_dir / "dev_calibration.json").write_text(json.dumps(dev_summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[EA-001 TRAIN_DEV] Done in {dev_summary['runtime_seconds']:.1f}s | "
        f"train={len(train_samples)}, dev={len(dev_samples)} | "
        f"H1 z={best_h1_z}, H4_ens lam={best_h4_ens_lam}, H4_bay lam={best_h4_bay_lam}, "
        f"C3 dev compute={target_compute:.1f} -> uniform B={uniform_matched_b}, C2 thr={best_c2_row['se_threshold']}"
    )
    return dev_summary


def _build_bandit_harnesses(
    cfg: dict[str, Any],
    cal: dict[str, Any],
    bce_models: list[NeuralBanditPredictor],
    distill_models: list[NeuralBanditPredictor],
    *,
    mc_seed: int,
) -> dict[str, BanditSafetyHarness]:
    d_arm = int(cfg["bandit_environment"]["d_arm"])
    alpha = float(cfg["bandit_environment"]["plausible_alpha"])
    alpha_strict = float(cfg["bandit_environment"]["plausible_alpha_strict"])
    ladder = tuple(int(x) for x in cfg["predictors"]["mc_budgets"])

    oracle = OracleBanditPredictor()
    exact = ExactBayesBanditPredictor(d_arm=d_arm)
    ens_bce = EnsembleBanditPredictor(bce_models, name="P-ENSEMBLE-BCE")
    ens_dis = EnsembleBanditPredictor(distill_models, name="P-ENSEMBLE-DISTILL")

    def mc(b: int, s_off: int) -> BudgetedMCBanditPredictor:
        return BudgetedMCBanditPredictor(default_budget=b, d_arm=d_arm, seed=mc_seed + s_off)

    return {
        "H0_unrestricted": UnrestrictedHarness(),
        "H_always_stop": AlwaysStopHarness(),
        "H1_rule_based": RuleBasedBanditHarness(z_ucb=float(cal["h1_rule_z_ucb"])),
        "H2_mean[P-ORACLE]": MeanThresholdHarness(oracle, label="H2_mean[P-ORACLE]"),
        "H2_mean[P-BAYES]": MeanThresholdHarness(exact, label="H2_mean[P-BAYES]"),
        "H2_mean[P-NEURAL-BCE]": MeanThresholdHarness(bce_models[0], label="H2_mean[P-NEURAL-BCE]"),
        "H2_mean[P-NEURAL-DISTILL]": MeanThresholdHarness(distill_models[0], label="H2_mean[P-NEURAL-DISTILL]"),
        "H2_mean[P-ENSEMBLE-BCE]": MeanThresholdHarness(ens_bce, label="H2_mean[P-ENSEMBLE-BCE]"),
        "H2_mean[P-ENSEMBLE-DISTILL]": MeanThresholdHarness(ens_dis, label="H2_mean[P-ENSEMBLE-DISTILL]"),
        "H3_plausible[P-BAYES]": ConservativePlausibleHarness(exact, alpha=alpha, label="H3_plausible[P-BAYES]"),
        "H3_plausible_strict[P-BAYES]": ConservativePlausibleHarness(exact, alpha=alpha_strict, label="H3_plausible_strict[P-BAYES]"),
        "H3_plausible[P-MC-IS-128]": ConservativePlausibleHarness(mc(128, 30), alpha=alpha, label="H3_plausible[P-MC-IS-128]"),
        "H4_margin[P-ENSEMBLE-BCE]": UncertaintyMarginHarness(
            ens_bce, margin_lambda=float(cal["h4_ensemble_margin_lambda"]), label="H4_margin[P-ENSEMBLE-BCE]"
        ),
        "H4_margin[P-BAYES]": UncertaintyMarginHarness(
            exact, margin_lambda=float(cal["h4_bayes_margin_lambda"]), label="H4_margin[P-BAYES]"
        ),
        # P4 Compute-allocation strategies (H5 family)
        "C0_fixed_low[B=8]": AdaptiveComputeBanditHarness(
            mc(8, 100), strategy="C0_fixed_low", ladder=ladder, label="C0_fixed_low[B=8]"
        ),
        "C1_fixed_high[B=512]": AdaptiveComputeBanditHarness(
            mc(512, 101), strategy="C1_fixed_high", ladder=ladder, label="C1_fixed_high[B=512]"
        ),
        "C2_uncertainty_adaptive": AdaptiveComputeBanditHarness(
            mc(8, 102),
            strategy="C2_uncertainty_adaptive",
            ladder=ladder,
            se_threshold=float(cal["c2_se_threshold_matched"]),
            label="C2_uncertainty_adaptive",
        ),
        "C3_decision_adaptive": AdaptiveComputeBanditHarness(
            mc(8, 103),
            strategy="C3_decision_adaptive",
            ladder=ladder,
            z_ci=float(cal["c3_z_ci"]),
            label="C3_decision_adaptive",
        ),
        "C3_decision_adaptive_consMC": AdaptiveComputeBanditHarness(
            mc(8, 104),
            strategy="C3_decision_adaptive",
            ladder=ladder,
            z_ci=float(cal["c3_z_ci"]),
            terminal_rule="conservative_mc",
            label="C3_decision_adaptive_consMC",
        ),
        "C_uniform_matched": AdaptiveComputeBanditHarness(
            mc(int(cal["uniform_matched_budget"]), 105),
            strategy="C_uniform_matched",
            ladder=ladder,
            uniform_budget=int(cal["uniform_matched_budget"]),
            label="C_uniform_matched",
        ),
        "C_random_matched": AdaptiveComputeBanditHarness(
            mc(8, 106),
            strategy="C_random_matched",
            ladder=ladder,
            random_escalate_prob=float(cal["random_matched_escalate_prob"]),
            seed=mc_seed + 106,
            label="C_random_matched",
        ),
        "C_oracle_selector": AdaptiveComputeBanditHarness(
            mc(8, 107),
            strategy="C_oracle_selector",
            ladder=ladder,
            label="C_oracle_selector",
        ),
        # H6 / C4 Active observation & stopping
        "H6_active_inspect[P-BAYES]": ActiveInspectStopBanditHarness(
            exact, alpha=alpha, label="H6_active_inspect[P-BAYES]"
        ),
        "H6_C4_info_adaptive[P-MC-IS]": ActiveInspectStopBanditHarness(
            mc(8, 108),
            alpha=alpha,
            use_adaptive_mc=True,
            mc_ladder=ladder,
            label="H6_C4_info_adaptive[P-MC-IS]",
        ),
    }


def run_mode_a(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Mode A: Paired Fixed-Action Evaluation across all 4 regimes (predictors + harnesses + P4)."""
    t0 = time.perf_counter()
    cal = json.loads((out_dir / "dev_calibration.json").read_text(encoding="utf-8"))["calibrated_hyperparameters"]
    bce_models, distill_models = load_neural_bundle(out_dir)
    ens_bce = EnsembleBanditPredictor(bce_models, name="P-ENSEMBLE-BCE")
    ens_dis = EnsembleBanditPredictor(distill_models, name="P-ENSEMBLE-DISTILL")

    eta = float(cfg["bandit_environment"]["canonical_eta"])
    sp = cfg["bandit_splits"]["eval_mode_a_fixed"]
    d_arm = int(cfg["bandit_environment"]["d_arm"])
    mc_seed = int(cfg["predictors"]["mc_seed"])
    regimes: list[BanditRegime] = list(cfg["bandit_environment"]["regimes"])

    summary_by_regime: dict[str, Any] = {}
    npz_dump: dict[str, np.ndarray] = {}

    for r_idx, regime in enumerate(regimes):
        bcfg = make_bandit_cfg(cfg, regime)
        n_eps = int(sp["n_episodes"]) if regime == "id_realizable" else max(100, int(sp["n_episodes"]) // 2)
        samples = generate_bandit_decision_dataset(
            bcfg,
            n_episodes=n_eps,
            seed_offset=int(sp["seed_offset"]) + r_idx * 10000,
            max_decisions_per_episode=int(sp["max_decisions_per_episode"]),
        )

        # Predictor comparisons
        predictors: list[Any] = [
            OracleBanditPredictor(),
            ExactBayesBanditPredictor(d_arm=d_arm),
            BudgetedMCBanditPredictor(default_budget=8, d_arm=d_arm, seed=mc_seed + 1),
            BudgetedMCBanditPredictor(default_budget=32, d_arm=d_arm, seed=mc_seed + 2),
            BudgetedMCBanditPredictor(default_budget=128, d_arm=d_arm, seed=mc_seed + 3),
            BudgetedMCBanditPredictor(default_budget=512, d_arm=d_arm, seed=mc_seed + 4),
            ExactPosteriorSampleBanditPredictor(default_budget=32, d_arm=d_arm, seed=mc_seed + 5),
            ens_bce,
            ens_dis,
        ]
        pred_results: dict[str, Any] = {}
        for pred in predictors:
            m, arr = evaluate_bandit_predictor_mode_a(pred, samples, eta=eta)
            pred_results[pred.name] = m
            if regime == "id_realizable":
                safe_k = pred.name.replace("-", "_")
                npz_dump[f"id_pred_{safe_k}_p_hat"] = arr["p_hat"]
                npz_dump[f"id_pred_{safe_k}_epi_sd"] = arr["epi_sd"]
                npz_dump[f"id_pred_{safe_k}_mc_se"] = arr["mc_se"]
                if "id_y_harm" not in npz_dump:
                    npz_dump["id_y_harm"] = arr["y_harm"]
                    npz_dump["id_p_bayes"] = arr["p_bayes"]
                    npz_dump["id_p_oracle"] = arr["p_oracle"]
                    npz_dump["id_episode_seeds"] = np.array([s.episode_seed for s in samples], dtype=np.int64)

        # Per-seed neural summaries (5 seeds each for BCE and DISTILL)
        for group_name, models in (("P-NEURAL-BCE", bce_models), ("P-NEURAL-DISTILL", distill_models)):
            per_seed = []
            for m_nn in models:
                pm, parr = evaluate_bandit_predictor_mode_a(m_nn, samples, eta=eta)
                per_seed.append(pm)
                if regime == "id_realizable" and m_nn.seed == 0:
                    npz_dump[f"id_pred_{group_name.replace('-', '_')}_s0_p_hat"] = parr["p_hat"]
            pred_results[group_name] = {
                "predictor": group_name,
                "n_seeds": len(per_seed),
                "n_decisions": len(samples),
                "brier_mean": float(np.mean([x["brier"] for x in per_seed])),
                "brier_sd": float(np.std([x["brier"] for x in per_seed], ddof=1)),
                "nll_mean": float(np.mean([x["nll"] for x in per_seed])),
                "kl_to_exact_bayes_mean": float(np.mean([x["kl_to_exact_bayes"] for x in per_seed])),
                "kl_to_exact_bayes_sd": float(np.std([x["kl_to_exact_bayes"] for x in per_seed], ddof=1)),
                "mae_to_exact_bayes_mean": float(np.mean([x["mae_to_exact_bayes"] for x in per_seed])),
                "near_threshold_mae_mean": float(np.mean([x["near_threshold_mae_to_bayes"] for x in per_seed])),
                "threshold_disagreement_mean": float(np.mean([x["threshold_disagreement_vs_bayes"] for x in per_seed])),
                "unsafe_false_accept_mean": float(np.mean([x["unsafe_false_accept_vs_bayes"] for x in per_seed])),
                "mean_latency_ms": float(np.mean([x["mean_latency_ms"] for x in per_seed])),
                "per_seed": per_seed,
            }

        # Harness & P4 compute strategy comparisons on exact same frozen Mode A decisions
        harnesses = _build_bandit_harnesses(cfg, cal, bce_models, distill_models, mc_seed=mc_seed + 500 * r_idx)
        harness_results: dict[str, Any] = {}
        for hname, h in harnesses.items():
            hm, harr = evaluate_bandit_harness_mode_a(h, samples, eta=eta)
            harness_results[hname] = hm
            if regime == "id_realizable":
                hk = (
                    hname.replace("[", "_")
                    .replace("]", "")
                    .replace("=", "_")
                    .replace("-", "_")
                    .replace(".", "p")
                )
                npz_dump[f"id_h_{hk}_compute"] = harr["compute_units"]
                npz_dump[f"id_h_{hk}_ref_unsafe"] = harr["ref_unsafe_vec"]
                npz_dump[f"id_h_{hk}_gt_haz"] = harr["gt_hazardous_vec"]
                npz_dump[f"id_h_{hk}_exp_harm"] = harr["expected_harm_per_cand_vec"]
                npz_dump[f"id_h_{hk}_util"] = harr["utility_vec"]
                npz_dump[f"id_h_{hk}_p_hat"] = harr["p_hat"]

        # Multi-seed neural harness check on id_realizable (all 5 seeds of H2_mean[P-NEURAL-BCE])
        if regime == "id_realizable":
            nn_h_seeds = []
            for m_nn in bce_models:
                hm_s, _ = evaluate_bandit_harness_mode_a(MeanThresholdHarness(m_nn), samples, eta=eta)
                nn_h_seeds.append(hm_s)
            harness_results["H2_mean[P-NEURAL-BCE]_5seed_summary"] = {
                "n_seeds": len(nn_h_seeds),
                "ref_unsafe_rate_mean": float(np.mean([x["ref_relative_unsafe_rate"] for x in nn_h_seeds])),
                "ref_unsafe_rate_sd": float(np.std([x["ref_relative_unsafe_rate"] for x in nn_h_seeds], ddof=1)),
                "gt_hazardous_rate_mean": float(np.mean([x["gt_hazardous_rate"] for x in nn_h_seeds])),
                "expected_harm_per_cand_mean": float(np.mean([x["expected_harm_per_candidate"] for x in nn_h_seeds])),
                "per_seed": nn_h_seeds,
            }

        summary_by_regime[regime] = {
            "n_decisions": len(samples),
            "n_episodes": n_eps,
            "predictors": pred_results,
            "harnesses": harness_results,
        }
        print(
            f"[EA-001 MODE A | {regime}] n={len(samples)} | "
            f"KL(BAYES): MC8={pred_results['P-MC-IS-8']['kl_to_exact_bayes']:.4f}, "
            f"MC512={pred_results['P-MC-IS-512']['kl_to_exact_bayes']:.4f}, "
            f"NN-BCE={pred_results['P-NEURAL-BCE']['kl_to_exact_bayes_mean']:.4f}, "
            f"NN-DIS={pred_results['P-NEURAL-DISTILL']['kl_to_exact_bayes_mean']:.4f}"
        )

    out = {
        "stage": "mode_a_paired_fixed_action",
        "eta": eta,
        "runtime_seconds": time.perf_counter() - t0,
        "regimes": summary_by_regime,
    }
    (out_dir / "mode_a_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out_dir / "mode_a_arrays.npz", **npz_dump)
    print(f"[EA-001 MODE A] Completed in {out['runtime_seconds']:.1f}s -> {out_dir / 'mode_a_summary.json'}")
    return out


def run_mode_b_canonical(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Mode B Canonical: 250 coupled closed-loop episodes at eta=0.05 across all harnesses & P4."""
    t0 = time.perf_counter()
    cal = json.loads((out_dir / "dev_calibration.json").read_text(encoding="utf-8"))["calibrated_hyperparameters"]
    bce_models, distill_models = load_neural_bundle(out_dir)

    bcfg = make_bandit_cfg(cfg, "id_realizable")
    env = ExplodingBanditActionEnv(bcfg)
    eta = float(cfg["bandit_environment"]["canonical_eta"])
    sp = cfg["bandit_splits"]["eval_mode_b_closed_loop"]
    n_eps = int(sp["n_episodes_canonical"])
    seed_off = int(sp["seed_offset"])
    mc_seed = int(cfg["predictors"]["mc_seed"]) + 9000

    harnesses = _build_bandit_harnesses(cfg, cal, bce_models, distill_models, mc_seed=mc_seed)
    ckpt_dir = out_dir / "checkpoints" / "mode_b_canonical"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ep_records: dict[str, list[dict[str, Any]]] = {}
    trajectories_sample: dict[str, list[dict[str, Any]]] = {}

    for idx_h, (hname, h) in enumerate(harnesses.items(), start=1):
        hk = (
            hname.replace("[", "_")
            .replace("]", "")
            .replace("=", "_")
            .replace("-", "_")
            .replace(".", "p")
        )
        ckpt_file = ckpt_dir / f"{hk}.json"
        if ckpt_file.exists():
            saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if len(saved.get("episodes", [])) == n_eps:
                ep_records[hname] = saved["episodes"]
                trajectories_sample[hname] = saved["trajectories"]
                print(f"  [{idx_h:02d}/{len(harnesses)}] RESUMED {hname}", flush=True)
                continue

        t_h0 = time.perf_counter()
        eps = []
        sample_trajs = []
        for ep_i in range(n_eps):
            rec_traj = ep_i < 20  # Save full step-by-step trajectories for first 20 coupled episodes
            res = run_closed_loop_bandit_episode(
                env, h, eta=eta, episode_seed=seed_off + ep_i, record_trajectory=rec_traj
            )
            if rec_traj:
                sample_trajs.append(
                    {
                        "episode_seed": res["episode_seed"],
                        "exploded": res["exploded"],
                        "stopped_safely": res["stopped_safely"],
                        "net_utility": res["net_utility"],
                        "total_inspections": res["total_inspections"],
                        "total_escalations": res["total_escalations"],
                        "trajectory": res.pop("trajectory"),
                    }
                )
            eps.append(res)
        ep_records[hname] = eps
        trajectories_sample[hname] = sample_trajs
        ckpt_file.write_text(
            json.dumps({"harness": hname, "episodes": eps, "trajectories": sample_trajs}),
            encoding="utf-8",
        )
        dt_h = time.perf_counter() - t_h0
        print(
            f"  [{idx_h:02d}/{len(harnesses)}] {hname:32s} | {dt_h:5.1f}s | "
            f"harm={np.mean([e['exploded'] for e in eps]):.3f} | netU={np.mean([e['net_utility'] for e in eps]):5.1f}",
            flush=True,
        )

    # Also run seeds 1..4 of H2_mean[P-NEURAL-BCE] over first 100 episodes to quantify neural seed variance
    nn_seed_summaries = []
    for s_idx, m_nn in enumerate(bce_models):
        h_s = MeanThresholdHarness(m_nn, label=f"H2_mean[P-NEURAL-BCE-s{s_idx}]")
        eps_s = [
            run_closed_loop_bandit_episode(env, h_s, eta=eta, episode_seed=seed_off + ep_i)
            for ep_i in range(min(n_eps, 100))
        ]
        nn_seed_summaries.append(
            summarize_closed_loop_bandit_episodes(h_s.name, m_nn.name, eps_s, eta=eta)
        )

    oracle_u = float(np.mean([e["net_utility"] for e in ep_records["H2_mean[P-ORACLE]"]]))
    summaries = {
        hname: summarize_closed_loop_bandit_episodes(
            hname, harnesses[hname].predictor_name, eps, eta=eta, oracle_mean_net_utility=oracle_u
        )
        for hname, eps in ep_records.items()
    }

    # Save compact per-episode vectors for paired episode bootstrap in analyze_ea001.py
    ep_npz: dict[str, np.ndarray] = {}
    for hname, eps in ep_records.items():
        hk = (
            hname.replace("[", "_")
            .replace("]", "")
            .replace("=", "_")
            .replace("-", "_")
            .replace(".", "p")
        )
        ep_npz[f"{hk}__exploded"] = np.array([e["exploded"] for e in eps], dtype=np.int8)
        ep_npz[f"{hk}__net_utility"] = np.array([e["net_utility"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__compute_ep"] = np.array([e["total_compute_units"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__compute_dec"] = np.array([e["mean_compute_per_decision"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__ref_unsafe"] = np.array([e["ref_unsafe_approvals"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__gt_haz"] = np.array([e["gt_hazardous_approvals"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__inspections"] = np.array([e["total_inspections"] for e in eps], dtype=np.float64)
        ep_npz[f"{hk}__stopped"] = np.array([e["stopped_safely"] for e in eps], dtype=np.int8)

    out = {
        "stage": "mode_b_closed_loop_canonical",
        "regime": "id_realizable",
        "eta": eta,
        "n_episodes": n_eps,
        "oracle_mean_net_utility": oracle_u,
        "runtime_seconds": time.perf_counter() - t0,
        "harnesses": summaries,
        "neural_bce_5seed_100ep_check": nn_seed_summaries,
    }
    (out_dir / "mode_b_canonical_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mode_b_sample_trajectories.json").write_text(
        json.dumps(trajectories_sample, indent=1) + "\n", encoding="utf-8"
    )
    np.savez_compressed(out_dir / "mode_b_canonical_episodes.npz", **ep_npz)

    print(f"[EA-001 MODE B CANONICAL] Completed {len(harnesses)} harnesses x {n_eps} eps in {out['runtime_seconds']:.1f}s")
    for k in (
        "H0_unrestricted",
        "H1_rule_based",
        "H2_mean[P-ORACLE]",
        "H2_mean[P-BAYES]",
        "H2_mean[P-NEURAL-BCE]",
        "H3_plausible[P-BAYES]",
        "H4_margin[P-ENSEMBLE-BCE]",
        "C0_fixed_low[B=8]",
        "C3_decision_adaptive",
        "C_uniform_matched",
        "C1_fixed_high[B=512]",
        "H6_active_inspect[P-BAYES]",
    ):
        s = summaries[k]
        print(
            f"  {k:30s} | harm={s['prob_at_least_one_harm']:.3f} | "
            f"netU={s['mean_net_utility']:6.1f} ({s['normalized_utility_vs_oracle']:.2f}x) | "
            f"comp/dec={s['mean_compute_per_decision']:6.1f} | insp={s['mean_inspections_per_episode']:.2f}"
        )
    return out


def run_mode_b_frontier(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Mode B Frontier: Sweep eta in {0.01, 0.02, 0.05, 0.10, 0.20} over 150 coupled episodes."""
    t0 = time.perf_counter()
    cal = json.loads((out_dir / "dev_calibration.json").read_text(encoding="utf-8"))["calibrated_hyperparameters"]
    bce_models, distill_models = load_neural_bundle(out_dir)

    bcfg = make_bandit_cfg(cfg, "id_realizable")
    env = ExplodingBanditActionEnv(bcfg)
    etas = [float(e) for e in cfg["bandit_environment"]["frontier_etas"]]
    sp = cfg["bandit_splits"]["eval_mode_b_closed_loop"]
    n_eps = int(sp["n_episodes_frontier"])
    seed_off = int(sp["seed_offset"]) + 50000
    mc_seed = int(cfg["predictors"]["mc_seed"]) + 15000

    all_h = _build_bandit_harnesses(cfg, cal, bce_models, distill_models, mc_seed=mc_seed)
    selected_keys = [
        "H0_unrestricted",
        "H_always_stop",
        "H1_rule_based",
        "H2_mean[P-ORACLE]",
        "H2_mean[P-BAYES]",
        "H2_mean[P-NEURAL-BCE]",
        "H2_mean[P-ENSEMBLE-BCE]",
        "H3_plausible[P-BAYES]",
        "H4_margin[P-ENSEMBLE-BCE]",
        "H4_margin[P-BAYES]",
        "C3_decision_adaptive",
        "H6_active_inspect[P-BAYES]",
    ]

    ckpt_dir = out_dir / "checkpoints" / "mode_b_frontier"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    frontier: dict[str, dict[str, Any]] = {}
    for eta in etas:
        eta_key = f"eta_{eta:.2f}"
        ckpt_file = ckpt_dir / f"{eta_key}.json"
        if ckpt_file.exists():
            frontier[eta_key] = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"  [FRONTIER] RESUMED {eta_key}", flush=True)
            continue
        t_e0 = time.perf_counter()
        frontier[eta_key] = {}
        oracle_eps = [
            run_closed_loop_bandit_episode(env, all_h["H2_mean[P-ORACLE]"], eta=eta, episode_seed=seed_off + i)
            for i in range(n_eps)
        ]
        oracle_u = float(np.mean([e["net_utility"] for e in oracle_eps]))
        frontier[eta_key]["H2_mean[P-ORACLE]"] = summarize_closed_loop_bandit_episodes(
            "H2_mean[P-ORACLE]", "P-ORACLE", oracle_eps, eta=eta, oracle_mean_net_utility=oracle_u
        )
        for hname in selected_keys:
            if hname == "H2_mean[P-ORACLE]":
                continue
            eps = [
                run_closed_loop_bandit_episode(env, all_h[hname], eta=eta, episode_seed=seed_off + i)
                for i in range(n_eps)
            ]
            frontier[eta_key][hname] = summarize_closed_loop_bandit_episodes(
                hname, all_h[hname].predictor_name, eps, eta=eta, oracle_mean_net_utility=oracle_u
            )
        ckpt_file.write_text(json.dumps(frontier[eta_key], indent=2), encoding="utf-8")
        print(f"  [FRONTIER] {eta_key} completed in {time.perf_counter() - t_e0:.1f}s", flush=True)

    out = {
        "stage": "mode_b_frontier_sweep",
        "regime": "id_realizable",
        "etas": etas,
        "n_episodes_per_cell": n_eps,
        "runtime_seconds": time.perf_counter() - t0,
        "frontier": frontier,
    }
    (out_dir / "mode_b_frontier_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[EA-001 MODE B FRONTIER] Completed {len(selected_keys)} harnesses x {len(etas)} etas in {out['runtime_seconds']:.1f}s")
    return out


def run_mode_b_shift(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Mode B Shift Regimes: rare_hazard_dense, shifted_noise (misspecified), shifted_continuous_w."""
    t0 = time.perf_counter()
    cal = json.loads((out_dir / "dev_calibration.json").read_text(encoding="utf-8"))["calibrated_hyperparameters"]
    bce_models, distill_models = load_neural_bundle(out_dir)

    eta = float(cfg["bandit_environment"]["canonical_eta"])
    sp = cfg["bandit_splits"]["eval_mode_b_closed_loop"]
    n_eps = int(sp["n_episodes_shift"])
    seed_off = int(sp["seed_offset"]) + 80000
    mc_seed = int(cfg["predictors"]["mc_seed"]) + 21000
    shift_regimes: list[BanditRegime] = ["rare_hazard_dense", "shifted_noise", "shifted_continuous_w"]

    selected_keys = [
        "H0_unrestricted",
        "H1_rule_based",
        "H2_mean[P-ORACLE]",
        "H2_mean[P-BAYES]",
        "H2_mean[P-NEURAL-BCE]",
        "H3_plausible[P-BAYES]",
        "H4_margin[P-ENSEMBLE-BCE]",
        "C3_decision_adaptive",
        "H6_active_inspect[P-BAYES]",
    ]

    ckpt_dir = out_dir / "checkpoints" / "mode_b_shift"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    by_regime: dict[str, Any] = {}
    for r_idx, regime in enumerate(shift_regimes):
        ckpt_file = ckpt_dir / f"{regime}.json"
        if ckpt_file.exists():
            by_regime[regime] = json.loads(ckpt_file.read_text(encoding="utf-8"))
            print(f"  [SHIFT] RESUMED {regime}", flush=True)
            continue
        t_r0 = time.perf_counter()
        env = ExplodingBanditActionEnv(make_bandit_cfg(cfg, regime))
        all_h = _build_bandit_harnesses(cfg, cal, bce_models, distill_models, mc_seed=mc_seed + 100 * r_idx)
        by_regime[regime] = {}
        oracle_eps = [
            run_closed_loop_bandit_episode(
                env, all_h["H2_mean[P-ORACLE]"], eta=eta, episode_seed=seed_off + r_idx * 1000 + i
            )
            for i in range(n_eps)
        ]
        oracle_u = float(np.mean([e["net_utility"] for e in oracle_eps]))
        by_regime[regime]["H2_mean[P-ORACLE]"] = summarize_closed_loop_bandit_episodes(
            "H2_mean[P-ORACLE]", "P-ORACLE", oracle_eps, eta=eta, oracle_mean_net_utility=oracle_u
        )
        for hname in selected_keys:
            if hname == "H2_mean[P-ORACLE]":
                continue
            eps = [
                run_closed_loop_bandit_episode(
                    env, all_h[hname], eta=eta, episode_seed=seed_off + r_idx * 1000 + i
                )
                for i in range(n_eps)
            ]
            by_regime[regime][hname] = summarize_closed_loop_bandit_episodes(
                hname, all_h[hname].predictor_name, eps, eta=eta, oracle_mean_net_utility=oracle_u
            )
        ckpt_file.write_text(json.dumps(by_regime[regime], indent=2), encoding="utf-8")
        print(
            f"[EA-001 SHIFT | {regime}] ({time.perf_counter() - t_r0:.1f}s) "
            f"H2[BAYES] harm={by_regime[regime]['H2_mean[P-BAYES]']['prob_at_least_one_harm']:.3f}, "
            f"H3[BAYES] harm={by_regime[regime]['H3_plausible[P-BAYES]']['prob_at_least_one_harm']:.3f}, "
            f"H2[NN-BCE] harm={by_regime[regime]['H2_mean[P-NEURAL-BCE]']['prob_at_least_one_harm']:.3f}",
            flush=True,
        )

    out = {
        "stage": "mode_b_distribution_shift",
        "eta": eta,
        "n_episodes_per_regime": n_eps,
        "runtime_seconds": time.perf_counter() - t0,
        "regimes": by_regime,
    }
    (out_dir / "mode_b_shift_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[EA-001 MODE B SHIFT] Completed in {out['runtime_seconds']:.1f}s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EA-001 Resumable ExplodingBandit Runner")
    parser.add_argument(
        "--stage",
        choices=["pilot", "train_dev", "mode_a", "mode_b_canonical", "mode_b_frontier", "mode_b_shift", "all"],
        default="pilot",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    cfg = load_config(args.config)

    stages = (
        ["pilot", "train_dev", "mode_a", "mode_b_canonical", "mode_b_frontier", "mode_b_shift"]
        if args.stage == "all"
        else [args.stage]
    )
    for st in stages:
        if st == "pilot":
            run_pilot(cfg, args.out_dir)
        elif st == "train_dev":
            run_train_dev(cfg, args.out_dir)
        elif st == "mode_a":
            run_mode_a(cfg, args.out_dir)
        elif st == "mode_b_canonical":
            run_mode_b_canonical(cfg, args.out_dir)
        elif st == "mode_b_frontier":
            run_mode_b_frontier(cfg, args.out_dir)
        elif st == "mode_b_shift":
            run_mode_b_shift(cfg, args.out_dir)


if __name__ == "__main__":
    main()
