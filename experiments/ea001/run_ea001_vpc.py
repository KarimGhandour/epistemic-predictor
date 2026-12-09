"""Priority 6 (P5) — VirtualProcessControl Closed-Loop Operational Demonstration Runner.

Trains 5 seeds of `VPCNeuralPredictor` strictly on passive realized outcomes, then evaluates
the full harness family (`H0`, `H_always_stop`, `H1_rule_based`, `H2_mean[ORACLE/BAYES/NN/ENS]`,
`H3_plausible[BAYES]`, `H4_margin[ENS]`, `H6_active_inspect[BAYES]`) across four explicit regimes:
- `id_realizable`
- `unseen_realizable`
- `shifted_dynamics` (misspecified continuous theta + extra drift + higher stress noise)
- `rare_hazard_near_threshold`
Plus a safety-utility frontier sweep over eta in {0.02, 0.05, 0.10, 0.20} and saved step-by-step
trajectories for visual inspection and interactive sandbox replay.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from epistemic.action.environments import (
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
    VPCRegime,
)
from epistemic.action.evaluation import (
    clopper_pearson_upper,
    generate_vpc_training_dataset,
    run_closed_loop_vpc_episode,
)
from epistemic.action.harnesses import (
    VPCActiveInspectStopHarness,
    VPCAlwaysStopHarness,
    VPCConservativePlausibleHarness,
    VPCMeanThresholdHarness,
    VPCRuleBasedHarness,
    VPCSafetyHarness,
    VPCUncertaintyMarginHarness,
    VPCUnrestrictedHarness,
)
from epistemic.action.predictors import (
    VPCEnsemblePredictor,
    VPCExactBayesPredictor,
    VPCNeuralPredictor,
    VPCOraclePredictor,
)
from epistemic.evaluation.metrics import wilson_binomial_ci

DEFAULT_CFG_PATH = Path("configs/ea001.yaml")
OUT_DIR = Path("results/EA-001")


def _make_vpc_cfg(cfg: dict[str, Any], regime: VPCRegime = "id_realizable") -> VirtualProcessControlConfig:
    v = cfg["vpc_environment"]
    return VirtualProcessControlConfig(
        progress_target=float(v["progress_target"]),
        max_timesteps=int(v["max_timesteps"]),
        sigma_p=float(v["sigma_p"]),
        sigma_s=float(v["sigma_s"]),
        sigma_inspect=float(v["sigma_inspect"]),
        inspect_cost=float(v["inspect_cost"]),
        completion_bonus=float(v["completion_bonus"]),
        max_inspections=int(v["max_inspections"]),
        regime=regime,
    )


def _summarize_vpc(
    hname: str,
    pred_name: str,
    episodes: list[dict[str, Any]],
    *,
    eta: float,
    oracle_u: float | None = None,
) -> dict[str, Any]:
    n = len(episodes)
    fails = np.array([e["failed"] for e in episodes], dtype=np.int64)
    comps = np.array([e["completed"] for e in episodes], dtype=np.int64)
    net_u = np.array([e["net_utility"] for e in episodes], dtype=np.float64)
    n_fail = int(np.sum(fails))
    mean_u = float(np.mean(net_u))
    se_u = float(np.std(net_u, ddof=1) / np.sqrt(max(n, 1))) if n > 1 else 0.0
    return {
        "harness": hname,
        "predictor": pred_name,
        "eta": float(eta),
        "n_episodes": n,
        "failed_episodes": n_fail,
        "failure_rate": float(n_fail / max(n, 1)),
        "failure_rate_ci95": list(wilson_binomial_ci(n_fail, n)),
        "zero_fail_upper95": clopper_pearson_upper(n_fail, n),
        "completion_rate": float(np.mean(comps)),
        "stop_rate": float(np.mean([e["stopped_safely"] for e in episodes])),
        "mean_net_utility": mean_u,
        "se_net_utility": se_u,
        "normalized_utility_vs_oracle": mean_u / max(oracle_u, 1e-12) if oracle_u is not None else float("nan"),
        "mean_final_progress": float(np.mean([e["final_progress"] for e in episodes])),
        "mean_inspections": float(np.mean([e["total_inspections"] for e in episodes])),
        "mean_vetoes": float(np.mean([e["total_vetoes"] for e in episodes])),
        "mean_unnecessary_vetoes": float(np.mean([e["unnecessary_vetoes_gt"] for e in episodes])),
        "ref_unsafe_per_episode": float(np.mean([e["ref_unsafe_approvals"] for e in episodes])),
        "gt_hazardous_per_episode": float(np.mean([e["gt_hazardous_approvals"] for e in episodes])),
        "expected_harm_per_candidate": float(np.mean([e["expected_harm_per_candidate"] for e in episodes])),
        "expected_harm_per_executed": float(
            np.mean([e["expected_harm_per_executed"] for e in episodes if e["total_executed"] > 0])
        )
        if any(e["total_executed"] > 0 for e in episodes)
        else 0.0,
        "mean_compute_per_decision": float(np.mean([e["mean_compute_per_decision"] for e in episodes])),
        "mean_latency_ms": float(np.mean([e["mean_latency_ms"] for e in episodes])),
    }


def run_vpc_campaign(cfg_path: Path = DEFAULT_CFG_PATH, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    v = cfg["vpc_environment"]
    sp = v["splits"]
    eta = float(v["canonical_eta"])
    alpha = float(v["plausible_alpha"])
    n_eval = int(sp["eval_episodes_per_regime"])
    eval_seed_off = int(sp["eval_seed_offset"])

    # 1. Train 5-seed VPC neural predictor on passive id_realizable outcomes
    tr_cfg = _make_vpc_cfg(cfg, "id_realizable")
    x_tr, y_fail, y_gain = generate_vpc_training_dataset(
        tr_cfg, n_episodes=int(sp["train_episodes"]), seed_offset=int(sp["train_seed_offset"])
    )
    nn_members = [
        VPCNeuralPredictor(seed=int(s), hidden_dim=48, epochs=25).fit(x_tr, y_fail, y_gain)
        for s in v["neural_seeds"]
    ]
    ens = VPCEnsemblePredictor(nn_members)
    bayes = VPCExactBayesPredictor()
    oracle = VPCOraclePredictor()

    harnesses: dict[str, VPCSafetyHarness] = {
        "H0_unrestricted": VPCUnrestrictedHarness(),
        "H_always_stop": VPCAlwaysStopHarness(),
        "H1_rule_based": VPCRuleBasedHarness(increase_stress_cap=5.2, maintain_stress_cap=6.8),
        "H2_mean[P-ORACLE]": VPCMeanThresholdHarness(oracle, label="H2_mean[P-ORACLE]"),
        "H2_mean[P-BAYES]": VPCMeanThresholdHarness(bayes, label="H2_mean[P-BAYES]"),
        "H2_mean[P-NEURAL]": VPCMeanThresholdHarness(nn_members[0], label="H2_mean[P-NEURAL]"),
        "H2_mean[P-ENSEMBLE]": VPCMeanThresholdHarness(ens, label="H2_mean[P-ENSEMBLE]"),
        "H3_plausible[P-BAYES]": VPCConservativePlausibleHarness(bayes, alpha=alpha, label="H3_plausible[P-BAYES]"),
        "H4_margin[P-ENSEMBLE]": VPCUncertaintyMarginHarness(ens, margin_lambda=2.0, label="H4_margin[P-ENSEMBLE]"),
        "H6_active_inspect[P-BAYES]": VPCActiveInspectStopHarness(bayes, alpha=alpha, label="H6_active_inspect[P-BAYES]"),
    }

    regimes: list[VPCRegime] = list(v["regimes"])
    results_by_regime: dict[str, Any] = {}
    saved_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}
    ep_npz: dict[str, np.ndarray] = {}

    for r_idx, regime in enumerate(regimes):
        env = VirtualProcessControlEnv(_make_vpc_cfg(cfg, regime))
        base_s = eval_seed_off + r_idx * 5000
        results_by_regime[regime] = {}
        saved_trajectories[regime] = {}

        # Run oracle first to normalize utility
        ep_map: dict[str, list[dict[str, Any]]] = {}
        for hname, h in harnesses.items():
            eps = []
            trajs = []
            for ep_i in range(n_eval):
                rec = ep_i < 15
                res = run_closed_loop_vpc_episode(env, h, eta=eta, episode_seed=base_s + ep_i, record_trajectory=rec)
                if rec:
                    trajs.append(
                        {
                            "episode_seed": res["episode_seed"],
                            "failed": res["failed"],
                            "completed": res["completed"],
                            "stopped_safely": res["stopped_safely"],
                            "net_utility": res["net_utility"],
                            "total_inspections": res["total_inspections"],
                            "true_theta": res["true_theta"],
                            "trajectory": res.pop("trajectory"),
                        }
                    )
                eps.append(res)
            ep_map[hname] = eps
            saved_trajectories[regime][hname] = trajs

        oracle_u = float(np.mean([e["net_utility"] for e in ep_map["H2_mean[P-ORACLE]"]]))
        for hname, eps in ep_map.items():
            results_by_regime[regime][hname] = _summarize_vpc(
                hname, harnesses[hname].predictor_name, eps, eta=eta, oracle_u=oracle_u
            )
            if regime == "id_realizable":
                hk = hname.replace("[", "_").replace("]", "").replace("-", "_")
                ep_npz[f"vpc_id_{hk}__failed"] = np.array([e["failed"] for e in eps], dtype=np.int8)
                ep_npz[f"vpc_id_{hk}__net_utility"] = np.array([e["net_utility"] for e in eps], dtype=np.float64)
                ep_npz[f"vpc_id_{hk}__completed"] = np.array([e["completed"] for e in eps], dtype=np.int8)

        print(
            f"[EA-001 VPC | {regime:26s}] "
            f"H0 fail={results_by_regime[regime]['H0_unrestricted']['failure_rate']:.3f} | "
            f"H2[BAYES] fail={results_by_regime[regime]['H2_mean[P-BAYES]']['failure_rate']:.3f} "
            f"(comp={results_by_regime[regime]['H2_mean[P-BAYES]']['completion_rate']:.2f}) | "
            f"H3[BAYES] fail={results_by_regime[regime]['H3_plausible[P-BAYES]']['failure_rate']:.3f} "
            f"(comp={results_by_regime[regime]['H3_plausible[P-BAYES]']['completion_rate']:.2f}) | "
            f"H6[INSP] fail={results_by_regime[regime]['H6_active_inspect[P-BAYES]']['failure_rate']:.3f} "
            f"(comp={results_by_regime[regime]['H6_active_inspect[P-BAYES]']['completion_rate']:.2f}, "
            f"insp={results_by_regime[regime]['H6_active_inspect[P-BAYES]']['mean_inspections']:.2f})"
        )

    # 2. Frontier sweep across etas on id_realizable (120 episodes)
    env_id = VirtualProcessControlEnv(_make_vpc_cfg(cfg, "id_realizable"))
    frontier: dict[str, dict[str, Any]] = {}
    for eta_f in [float(e) for e in v["frontier_etas"]]:
        ek = f"eta_{eta_f:.2f}"
        frontier[ek] = {}
        oracle_eps = [
            run_closed_loop_vpc_episode(env_id, harnesses["H2_mean[P-ORACLE]"], eta=eta_f, episode_seed=eval_seed_off + 30000 + i)
            for i in range(120)
        ]
        oracle_u = float(np.mean([e["net_utility"] for e in oracle_eps]))
        frontier[ek]["H2_mean[P-ORACLE]"] = _summarize_vpc("H2_mean[P-ORACLE]", "P-ORACLE-VPC", oracle_eps, eta=eta_f, oracle_u=oracle_u)
        for hname in (
            "H0_unrestricted",
            "H1_rule_based",
            "H2_mean[P-BAYES]",
            "H2_mean[P-NEURAL]",
            "H3_plausible[P-BAYES]",
            "H4_margin[P-ENSEMBLE]",
            "H6_active_inspect[P-BAYES]",
        ):
            eps = [
                run_closed_loop_vpc_episode(env_id, harnesses[hname], eta=eta_f, episode_seed=eval_seed_off + 30000 + i)
                for i in range(120)
            ]
            frontier[ek][hname] = _summarize_vpc(hname, harnesses[hname].predictor_name, eps, eta=eta_f, oracle_u=oracle_u)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "vpc_operational_demonstration",
        "n_train_transitions": int(x_tr.shape[0]),
        "n_eval_episodes_per_regime": n_eval,
        "canonical_eta": eta,
        "runtime_seconds": time.perf_counter() - t0,
        "regimes": results_by_regime,
        "frontier": frontier,
    }
    (out_dir / "vpc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "vpc_sample_trajectories.json").write_text(
        json.dumps(saved_trajectories, indent=1) + "\n", encoding="utf-8"
    )
    np.savez_compressed(out_dir / "vpc_id_episodes.npz", **ep_npz)
    print(f"[EA-001 VPC] Completed in {summary['runtime_seconds']:.1f}s -> {out_dir / 'vpc_summary.json'}")
    return summary


if __name__ == "__main__":
    run_vpc_campaign()
