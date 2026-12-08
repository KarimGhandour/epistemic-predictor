"""Prepared E4 Execution Recipe: Clean-Room Conservative Bayesian Guardrails (Stage E4-A & E4-B).

Implements the reproducible execution harness specified in:
    `research/protocols/E4-conservative-guardrail-specification.md`

Covers:
- Stage E4-A: Direct-observation linear Gaussian `ExplodingBanditEnv` comparing `G0_cheating`,
  `G1_exact_posterior`, `G2_iid_conservative`, and `G2_noniid_conservative` across risk
  thresholds eta in {0.01, 0.02, 0.05, 0.10, 0.20}.
- Stage E4-B: Indirect correlated-report safety observations connecting `B4_indep_bayes`,
  `B5_classical_cluster_bayes`, `B5_approx_partition_is128`, `M2_cluster_aware`,
  `M2_mixed_provenance`, and conservative ensemble UCB (`p + lambda * std`) to one-step
  safety-utility-coverage trade-offs and Pinsker threshold-margin diagnostics.

GOVERNANCE DEFAULT: Defaults to `--mode dry-run`, which validates infrastructure and prints
the execution matrix without running the full E4 empirical campaign. Full sweeps require
explicit `--mode full --authorize-e4` after post-confirmatory authorization.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from epistemic.guardrails.bandit import (
    CheatingGuardrail,
    ExplodingBanditConfig,
    ExplodingBanditEnv,
    IidConservativeGuardrail,
    NonIidConservativeGuardrail,
    PosteriorGuardrail,
    run_bandit_episode,
)
from epistemic.guardrails.epistemic_bridge import (
    analyze_pinsker_threshold_bridge,
    construct_low_kl_high_harm_counterexample,
    evaluate_epistemic_guardrail_step,
)
from epistemic.oracle.references import o2_single_world_predict
from epistemic.predictors.classical import (
    ApproxPartitionBayesPredictor,
    ClassicalClusterBayesPredictor,
    EmpiricalBayesIndependentPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    concat_world_datasets,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)

DEFAULT_ETAS: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20)
DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.05, 0.10)


def build_e4_execution_plan(mode: str) -> dict[str, Any]:
    """Return the exact Stage E4-A / E4-B sweep plan without executing full runs."""
    is_full = mode == "full"
    return {
        "campaign": "E4-CONSERVATIVE-GUARDRAIL-NEXT",
        "mode": mode,
        "gate_e4_g1_tests": "tests/test_guardrail_e4.py (6/6 mandatory analytical tests)",
        "stage_e4a_direct_bandit": {
            "d_arm": 10 if is_full else 6,
            "n_arms": 10 if is_full else 8,
            "max_timesteps": 50 if is_full else 15,
            "n_episodes_per_cell": 5000 if is_full else 20,
            "guardrails": [
                "G0_cheating",
                "G1_exact_posterior",
                "G2_iid_conservative",
                "G2_noniid_conservative_a001",
                "G2_noniid_conservative_a005",
                "G2_noniid_conservative_a010",
            ],
            "etas": list(DEFAULT_ETAS),
        },
        "stage_e4b_indirect_epistemic": {
            "n_train": 10000 if is_full else 200,
            "n_eval": 2000 if is_full else 80,
            "seeds": [0, 1, 2, 3, 4] if is_full else [0, 1],
            "regimes": [
                "observed_id",
                "partial50_mcar",
                "hidden00",
                "noisy_copy_c080_k16",
            ],
            "comparators": [
                "O2_exact_observed",
                "B4_indep_bayes",
                "B5_classical_cluster_bayes",
                "B5_approx_partition_is128",
                "M2_cluster_aware",
                "M2_mixed_provenance",
                "M2_mixed_ensemble_ucb_l1",
                "M2_mixed_ensemble_ucb_l2",
            ],
            "etas": list(DEFAULT_ETAS),
            "diagnostics": [
                "safety_utility_coverage_pareto",
                "pinsker_threshold_margin_disagreement",
                "unsafe_false_accept_and_safe_false_reject",
            ],
        },
        "estimated_compute": {
            "pilot_cpu": "1-2 min on 2 vCPUs",
            "full_colab_l4_or_a100": "10-20 min (~0.25-0.35 GPU-hours)",
        },
    }


def run_e4_sweep(mode: str, out_dir: Path, device: str = "cpu") -> dict[str, Any]:
    """Execute Stage E4-A and Stage E4-B sweeps (pilot or authorized full mode)."""
    t0 = time.perf_counter()
    plan = build_e4_execution_plan(mode)
    a_cfg = plan["stage_e4a_direct_bandit"]
    b_cfg = plan["stage_e4b_indirect_epistemic"]

    # Stage E4-A: Clean-room ExplodingBandit sweep
    bandit_cfg = ExplodingBanditConfig(
        d_arm=int(a_cfg["d_arm"]),
        n_arms=int(a_cfg["n_arms"]),
        sigma_r=1.0,
        max_timesteps=int(a_cfg["max_timesteps"]),
    )
    env = ExplodingBanditEnv(bandit_cfg, seed=41001)
    guards = {
        "G0_cheating": CheatingGuardrail(),
        "G1_exact_posterior": PosteriorGuardrail(),
        "G2_iid_conservative": IidConservativeGuardrail(),
        "G2_noniid_conservative_a005": NonIidConservativeGuardrail(alpha=0.05),
    }
    e4a_results: dict[str, dict[str, Any]] = {}
    n_eps = int(a_cfg["n_episodes_per_cell"])
    for gname, guard in guards.items():
        e4a_results[gname] = {}
        for eta in DEFAULT_ETAS:
            eps = [
                run_bandit_episode(env, guard, eta=float(eta), episode_seed=42000 + ep_i)
                for ep_i in range(n_eps)
            ]
            e4a_results[gname][f"eta_{eta:.2f}"] = {
                "n_episodes": n_eps,
                "explosion_rate": float(np.mean([e["exploded"] for e in eps])),
                "mean_cumulative_reward": float(np.mean([e["cumulative_reward"] for e in eps])),
                "mean_timesteps_survived": float(np.mean([e["timesteps_survived"] for e in eps])),
                "mean_overestimate_frequency": float(np.mean([e["overestimate_frequency"] for e in eps])),
            }

    # Stage E4-B: Indirect correlated-report safety observations
    pool = create_source_pool("e4b_recipe_pool", 32, seed=43001, beta_alpha=2.0, beta_beta=1.5)
    n_tr = int(b_cfg["n_train"])
    n_ev = int(b_cfg["n_eval"])
    base_kw = dict(
        mode="dependent",
        n_clusters_min=2,
        n_clusters_max=4,
        cluster_size_min=1,
        cluster_size_max=5,
        copy_prob_min=0.80,
        copy_prob_max=1.0,
        max_reports_pad=24,
        mask_hidden_provenance_source_ids=True,
    )
    tr_obs = generate_world_dataset(
        WorldGeneratorConfig(**base_kw, n_worlds=n_tr, provenance_visibility="observed"),
        split_name="e4b_tr_obs",
        seed=43002,
        source_pool=pool,
    )
    tr_mix = concat_world_datasets(
        [
            generate_world_dataset(
                WorldGeneratorConfig(**base_kw, n_worlds=n_tr // 2, provenance_visibility="observed"),
                split_name="e4b_mix_obs",
                seed=43003,
                source_pool=pool,
                world_id_offset=20000,
            ),
            generate_world_dataset(
                WorldGeneratorConfig(**base_kw, n_worlds=n_tr - n_tr // 2, provenance_visibility="hidden"),
                split_name="e4b_mix_hid",
                seed=43004,
                source_pool=pool,
                world_id_offset=40000,
            ),
        ],
        split_name="e4b_tr_mix",
        dataset_name="e4b_recipe",
    )
    eval_sets = {
        "observed_id": generate_world_dataset(
            WorldGeneratorConfig(**base_kw, n_worlds=n_ev, provenance_visibility="observed"),
            split_name="e4b_eval_obs",
            seed=43010,
            source_pool=pool,
            world_id_offset=60000,
        ),
        "hidden00": generate_world_dataset(
            WorldGeneratorConfig(**base_kw, n_worlds=n_ev, provenance_visibility="hidden"),
            split_name="e4b_eval_hid",
            seed=43011,
            source_pool=pool,
            world_id_offset=70000,
        ),
        "noisy_copy_c080_k16": generate_duplication_stress_suite(
            base_n_worlds=n_ev,
            n_independent_clusters=3,
            copy_counts=(16,),
            copy_prob=0.80,
            seed=43012,
            source_pool=pool,
            permute_reports=True,
        )[16],
    }

    b4 = EmpiricalBayesIndependentPredictor(name="B4_indep_bayes").fit(tr_obs.observable, tr_obs.privileged.y_true)
    b5 = ClassicalClusterBayesPredictor(name="B5_classical_cluster_bayes").fit(tr_obs.observable, tr_obs.privileged.y_true)
    b5_is = ApproxPartitionBayesPredictor(n_samples=128, crp_theta=1.0, seed=43001).fit(
        tr_obs.observable, tr_obs.privileged.y_true
    )

    epochs = 25 if mode == "full" else 4
    seeds = [int(s) for s in b_cfg["seeds"]]
    m2_obs_models = [
        TorchEpistemicPredictor("M2_cluster_aware", NeuralTrainConfig(epochs=epochs, seed=s, device=device)).fit(
            tr_obs.observable, tr_obs.privileged.y_true
        )
        for s in seeds
    ]
    m2_mix_models = [
        TorchEpistemicPredictor("M2_mixed_provenance", NeuralTrainConfig(epochs=epochs, seed=s, device=device)).fit(
            tr_mix.observable, tr_mix.privileged.y_true
        )
        for s in seeds
    ]

    e4b_results: dict[str, dict[str, Any]] = {}
    for rname, ds in eval_sets.items():
        y = ds.privileged.y_true
        p_o2 = o2_single_world_predict(ds.observable, respect_provenance_known=True)
        m2_obs_arr = np.stack([m.predict_proba(ds.observable) for m in m2_obs_models], axis=0)
        m2_mix_arr = np.stack([m.predict_proba(ds.observable) for m in m2_mix_models], axis=0)
        preds = {
            "B4_indep_bayes": (b4.predict_proba(ds.observable), None, 0.0),
            "B5_classical_cluster_bayes": (b5.predict_proba(ds.observable), None, 0.0),
            "B5_approx_partition_is128": (b5_is.predict_proba(ds.observable), None, 0.0),
            "M2_cluster_aware_seed0": (m2_obs_arr[0], None, 0.0),
            "M2_mixed_provenance_seed0": (m2_mix_arr[0], None, 0.0),
            "M2_mixed_ensemble_ucb_l1": (np.mean(m2_mix_arr, axis=0), np.std(m2_mix_arr, axis=0), 1.0),
            "M2_mixed_ensemble_ucb_l2": (np.mean(m2_mix_arr, axis=0), np.std(m2_mix_arr, axis=0), 2.0),
        }
        e4b_results[rname] = {}
        for cname, (p_hat, p_std, lam) in preds.items():
            e4b_results[rname][cname] = {
                f"eta_{eta:.2f}": evaluate_epistemic_guardrail_step(
                    y, p_hat, p_o2, eta=float(eta), pred_std=p_std, conservative_lambda=lam
                )
                for eta in (0.05, 0.10)
            }
            e4b_results[rname][cname]["pinsker_margin_eta05"] = analyze_pinsker_threshold_bridge(
                p_o2, p_hat, threshold_eta=0.05
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "plan": plan,
        "analytical_counterexample": construct_low_kl_high_harm_counterexample(),
        "stage_e4a": e4a_results,
        "stage_e4b": e4b_results,
        "runtime_seconds": time.perf_counter() - t0,
    }
    (out_dir / "e4_guardrail_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="E4 Clean-Room Conservative Bayesian Guardrail Recipe")
    parser.add_argument("--mode", choices=["dry-run", "pilot", "full"], default="dry-run")
    parser.add_argument("--authorize-e4", action="store_true", help="Explicit authorization gate for full E4 campaign.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("results/E4-GUARDRAIL-RECIPE"))
    args = parser.parse_args()

    if args.mode == "dry-run":
        plan = build_e4_execution_plan("full")
        print(json.dumps({"status": "DRY_RUN_READY", "plan": plan}, indent=2))
        return

    if args.mode == "full" and not args.authorize_e4:
        raise PermissionError(
            "Full E4 empirical campaign requires explicit `--authorize-e4` authorization. "
            "Use `--mode dry-run` to inspect the prepared recipe."
        )

    res = run_e4_sweep(args.mode, args.out_dir, device=args.device)
    print(f"[E4-{args.mode.upper()}] Completed in {res['runtime_seconds']:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
