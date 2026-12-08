"""Frozen Confirmatory Execution Harness v3.0 — EPISTEMIC-CONFIRMATORY-003.

Supports three strictly separated modes:
1. `--mode dev-smoke` (DEFAULT): Fast development-only end-to-end verification using dev-smoke
   seeds (77001). Never touches locked seeds or locked output directories.
2. `--mode benchmark-device`: Benchmarks CPU vs. CUDA training/inference speed, memory, and
   numerical compatibility on development-sized data before assuming CUDA is faster.
3. `--mode locked-confirmatory`: HARD-GATED locked confirmatory campaign. Requires BOTH
   `--release-locked-confirmatory` CLI flag AND environment variable
   `EPISTEMIC_LOCKED_RELEASE_TOKEN=AUTHORIZE_LOCKED_CONFIRMATORY_V3`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from epistemic.evaluation.metrics import (
    apply_temperature_scaling,
    brier_score,
    fit_temperature_scaling,
)
from epistemic.evaluation.registry import append_experiment_record, resolve_device
from epistemic.oracle.latent_graph import exact_latent_provenance_batch
from epistemic.oracle.references import (
    o1_privileged_predict,
    o2_single_world_predict,
    o3_cross_world_independent_predict,
    o4_claims_and_id_predict,
)
from epistemic.predictors.classical import (
    ApproxPartitionBayesPredictor,
    ClassicalClusterBayesPredictor,
    DawidSkenePredictor,
    EmpiricalBayesIndependentPredictor,
    HybridFallbackClusterPredictor,
    RobustShiftBayesPredictor,
    SmoothedVoteFrequencyPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    concat_world_datasets,
    create_source_pool,
    generate_duplication_stress_suite,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch

DEFAULT_CONFIG_PATH = Path("configs/confirmatory_v3.yaml")


def load_confirmatory_config(config_path: Path = DEFAULT_CONFIG_PATH) -> tuple[dict[str, Any], str]:
    """Load YAML config and return (config_dict, sha256_hex)."""
    raw = config_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return yaml.safe_load(raw.decode("utf-8")), sha


def verify_locked_release_authorization(cfg: dict[str, Any], cli_release_flag: bool) -> None:
    """Enforce dual-factor hard gate preventing accidental locked dataset generation or access."""
    guard = cfg["locked_release_guard"]
    env_name = str(guard["env_var_name"])
    req_val = str(guard["required_env_value"])
    actual_val = os.environ.get(env_name, "")
    if not cli_release_flag or actual_val != req_val:
        raise PermissionError(
            "LOCKED CONFIRMATORY RELEASE DENIED. Generating or evaluating locked datasets requires "
            f"BOTH `--release-locked-confirmatory` AND `{env_name}={req_val}`. "
            "Use `--mode dev-smoke` or `--mode benchmark-device` for development testing."
        )


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _collect_hardware_info(device: str) -> dict[str, Any]:
    """Capture verified runtime hardware & PyTorch accelerator metadata for auditability."""
    info: dict[str, Any] = {
        "device_used": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": int(os.cpu_count() or 1),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "vram_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def compare_state_matched_device_equivalence(
    cpu_predictor: TorchEpistemicPredictor,
    eval_obs: ObservableBatch,
    target_device: str,
) -> dict[str, float]:
    """Clone an exact trained CPU model state onto `target_device` and verify forward parity."""
    p_cpu = cpu_predictor.predict_proba(eval_obs)
    cloned = TorchEpistemicPredictor(
        arch=cpu_predictor.arch,
        train_config=copy.deepcopy(cpu_predictor.cfg),
        name=cpu_predictor.name,
    )
    cloned.device = torch.device(target_device)
    cloned.source_to_idx = dict(cpu_predictor.source_to_idx)
    assert cpu_predictor.model is not None
    cloned.model = copy.deepcopy(cpu_predictor.model).to(cloned.device)
    p_target = cloned.predict_proba(eval_obs)
    diff = np.abs(p_cpu - p_target)
    return {
        "state_matched_max_abs_pred_diff": float(np.max(diff)),
        "state_matched_mean_abs_pred_diff": float(np.mean(diff)),
    }


def run_device_benchmark(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Benchmark CPU vs. CUDA speed and exact state-matched forward numerical equivalence."""
    t_all = time.perf_counter()
    pool = create_source_pool("bench_pool", 32, seed=77901, beta_alpha=2.0, beta_beta=1.5)
    train_e1 = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=2000, mode="independent", n_reports_min=8, n_reports_max=8),
        split_name="bench_e1_train", seed=77902, source_pool=pool, world_id_offset=0,
    )
    eval_e1 = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=500, mode="independent", n_reports_min=8, n_reports_max=8),
        split_name="bench_e1_eval", seed=77903, source_pool=pool, world_id_offset=3000,
    )
    train_e2 = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=2000, mode="dependent", n_clusters_min=2, n_clusters_max=4,
            cluster_size_min=1, cluster_size_max=5, copy_prob_min=0.80, copy_prob_max=1.0,
            max_reports_pad=24, provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="bench_e2_train", seed=77904, source_pool=pool, world_id_offset=4000,
    )
    eval_e2 = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=500, mode="dependent", n_clusters_min=2, n_clusters_max=4,
            cluster_size_min=1, cluster_size_max=5, copy_prob_min=0.80, copy_prob_max=1.0,
            max_reports_pad=24, provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="bench_e2_eval", seed=77905, source_pool=pool, world_id_offset=7000,
    )

    devices = ["cpu"]
    cuda_info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        devices.append("cuda")
        props = torch.cuda.get_device_properties(0)
        cuda_info.update({
            "gpu_name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
        })

    results: dict[str, Any] = {
        "hardware": _collect_hardware_info("cuda" if torch.cuda.is_available() else "cpu"),
        "cuda_info": cuda_info,
        "by_device": {},
        "cpu_vs_cuda_compatibility": {},
    }
    cpu_fitted: dict[str, tuple[TorchEpistemicPredictor, ObservableBatch]] = {}
    brier_by_dev: dict[str, dict[str, float]] = {d: {} for d in devices}

    for dev in devices:
        dev_res: dict[str, Any] = {}
        for label, arch, tr_ds, ev_ds, drop_p in (
            ("M1_id_dropout_50", "M1_id_dropout", train_e1, eval_e1, 0.50),
            ("M2_cluster_aware", "M2_cluster_aware", train_e2, eval_e2, 0.0),
        ):
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model = TorchEpistemicPredictor(
                arch,
                NeuralTrainConfig(
                    epochs=10, batch_size=int(cfg["training"]["batch_size"]),
                    lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]),
                    hidden_dim=int(cfg["training"]["hidden_dim"]), seed=0,
                    source_id_dropout=drop_p, device=dev,
                ),
            ).fit(tr_ds.observable, tr_ds.privileged.y_true)
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            p = model.predict_proba(ev_ds.observable)
            inf_s = time.perf_counter() - t1
            brier_by_dev[dev][label] = float(brier_score(ev_ds.privileged.y_true, p))
            if dev == "cpu":
                cpu_fitted[label] = (model, ev_ds.observable)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated()) / (1024**2) if dev == "cuda" else 0.0
            )
            dev_res[label] = {
                "fit_seconds_10ep_2k": fit_s,
                "inference_seconds_500w": inf_s,
                "est_confirmatory_35ep_20k_single_seed_seconds": fit_s * 35.0,
                "eval_brier": brier_by_dev[dev][label],
                "parameters": model.count_parameters(),
                "peak_vram_mb": peak_vram_mb,
                "peak_rss_mb": _peak_rss_mb(),
            }
        results["by_device"][dev] = dev_res

    if "cuda" in devices:
        for label in ("M1_id_dropout_50", "M2_cluster_aware"):
            cpu_model, ev_obs = cpu_fitted[label]
            eq = compare_state_matched_device_equivalence(cpu_model, ev_obs, "cuda")
            cpu_t = results["by_device"]["cpu"][label]["fit_seconds_10ep_2k"]
            gpu_t = results["by_device"]["cuda"][label]["fit_seconds_10ep_2k"]
            results["cpu_vs_cuda_compatibility"][label] = {
                **eq,
                "max_abs_pred_diff": eq["state_matched_max_abs_pred_diff"],
                "end_to_end_brier_cpu": brier_by_dev["cpu"][label],
                "end_to_end_brier_cuda": brier_by_dev["cuda"][label],
                "end_to_end_brier_abs_diff": abs(brier_by_dev["cpu"][label] - brier_by_dev["cuda"][label]),
                "cuda_speedup_over_cpu": float(cpu_t / max(gpu_t, 1e-9)),
                "recommended_device": "cuda" if gpu_t < cpu_t else "cpu",
            }
    else:
        # Always verify CPU-to-CPU state-matched clone equivalence as baseline self-check
        for label in ("M1_id_dropout_50", "M2_cluster_aware"):
            cpu_model, ev_obs = cpu_fitted[label]
            results["cpu_vs_cuda_compatibility"][f"{label}_cpu_clone_selfcheck"] = (
                compare_state_matched_device_equivalence(cpu_model, ev_obs, "cpu")
            )
        results["recommendation"] = (
            "No CUDA device available on this host. Benchmark measured CPU baseline timing; "
            "re-run `--mode benchmark-device` inside Google Colab GPU runtime to verify CUDA speedup."
        )
    results["total_seconds"] = time.perf_counter() - t_all
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "device_benchmark.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


def _run_single_pool(
    pool_idx: int,
    pool_seed: int,
    cfg: dict[str, Any],
    *,
    config_sha256: str,
    n_train: int,
    n_cal: int,
    n_eval: int,
    n_small: int,
    seeds: list[int],
    epochs: int,
    batch_size: int,
    device: str,
    pool_out_dir: Path,
    world_id_offset: int,
    mode_tag: str,
) -> dict[str, Any]:
    """Execute full E1 + E2 + small-world paired evaluation for one independent source pool."""
    manifest_file = pool_out_dir / "pool_metadata.json"
    npz_file = pool_out_dir / "predictions.npz"
    if manifest_file.exists() and npz_file.exists():
        print(f"[pool {pool_idx}] Found completed checkpoint at {pool_out_dir}; skipping.")
        return json.loads(manifest_file.read_text(encoding="utf-8"))

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_pool = time.perf_counter()
    pool_out_dir.mkdir(parents=True, exist_ok=True)
    n_sources = int(cfg["confirmatory"]["n_sources_per_pool"])
    e1_cfg = cfg["e1_worlds"]
    e2_cfg = cfg["e2_worlds"]
    sw_cfg = cfg["small_worlds"]
    tr_cfg = cfg["training"]
    ens_seeds = [s for s in cfg["confirmatory"]["ensemble_seeds"] if s in seeds]
    if not ens_seeds:
        ens_seeds = list(seeds)

    # Disjoint seen and unseen source pools for this population replicate
    pool_seen = create_source_pool(
        f"{mode_tag}_pool{pool_idx}_seen", n_sources, seed=pool_seed,
        beta_alpha=float(e1_cfg["beta_alpha"]), beta_beta=float(e1_cfg["beta_beta"]),
        id_offset=pool_idx * 10000,
    )
    pool_unseen = create_source_pool(
        f"{mode_tag}_pool{pool_idx}_unseen", n_sources, seed=pool_seed + 500,
        beta_alpha=float(e1_cfg["beta_alpha"]), beta_beta=float(e1_cfg["beta_beta"]),
        id_offset=pool_idx * 10000 + 5000,
    )

    arrays_to_save: dict[str, np.ndarray] = {}
    dataset_manifests: dict[str, Any] = {}
    model_costs: dict[str, dict[str, Any]] = {}

    def _record_cost(
        name: str, *, fit_s: float, inf_s: float, params: int, neural: bool, ens_size: int = 1,
        mean_parts: float = 1.0, mean_ess: float | None = None,
    ) -> None:
        peak_vram = (
            float(torch.cuda.max_memory_allocated()) / (1024**2)
            if (device == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        model_costs[name] = {
            "fit_seconds": fit_s,
            "inference_seconds": inf_s,
            "parameters": int(params),
            "contains_neural_component": bool(neural),
            "ensemble_size": int(ens_size),
            "mean_partitions_evaluated": float(mean_parts),
            "mean_ess": None if mean_ess is None else float(mean_ess),
            "peak_rss_mb": _peak_rss_mb(),
            "peak_vram_mb": peak_vram,
        }

    # ========================== PART A: E1 (Independent Worlds) ==========================
    e1_base = dict(
        dataset_name=f"{mode_tag}_e1_pool{pool_idx}",
        mode="independent",
        n_reports_min=int(e1_cfg["n_reports_min"]),
        n_reports_max=int(e1_cfg["n_reports_max"]),
        prior_pi=float(e1_cfg["prior_pi"]),
        n_sources=n_sources,
        beta_alpha=float(e1_cfg["beta_alpha"]),
        beta_beta=float(e1_cfg["beta_beta"]),
        history_min=int(e1_cfg["history_min"]),
        history_max=int(e1_cfg["history_max"]),
    )
    e1_train = generate_world_dataset(
        WorldGeneratorConfig(**e1_base, n_worlds=n_train),
        split_name="e1_train", seed=pool_seed + 1, source_pool=pool_seen,
        world_id_offset=world_id_offset,
    )
    e1_eval_seen = generate_world_dataset(
        WorldGeneratorConfig(**e1_base, n_worlds=n_eval),
        split_name="e1_test_id_seen", seed=pool_seed + 2, source_pool=pool_seen,
        world_id_offset=world_id_offset + 30000,
    )
    e1_eval_unseen = generate_world_dataset(
        WorldGeneratorConfig(**e1_base, n_worlds=n_eval),
        split_name="e1_test_ood_unseen", seed=pool_seed + 3, source_pool=pool_unseen,
        world_id_offset=world_id_offset + 40000,
    )
    e1_eval_silent = generate_world_dataset(
        WorldGeneratorConfig(
            **e1_base, n_worlds=n_eval, reliability_shift_delta=float(e1_cfg["reliability_shift_delta"])
        ),
        split_name="e1_test_shift_silent", seed=pool_seed + 4, source_pool=pool_seen,
        world_id_offset=world_id_offset + 50000,
    )
    rng_rec = np.random.default_rng(pool_seed + 777)
    m_recent_val = int(e1_cfg["recent_shift_m"])
    m_rec = np.full_like(e1_eval_silent.observable.history_total, float(m_recent_val))
    k_rec = rng_rec.binomial(m_recent_val, e1_eval_silent.privileged.true_reliabilities).astype(np.float32)
    e1_obs_recent = ObservableBatch(
        world_ids=e1_eval_silent.observable.world_ids,
        claims=e1_eval_silent.observable.claims,
        mask=e1_eval_silent.observable.mask,
        source_ids=e1_eval_silent.observable.source_ids,
        history_correct=k_rec,
        history_total=m_rec,
        observed_cluster_ids=e1_eval_silent.observable.observed_cluster_ids,
        observed_copy_probs=e1_eval_silent.observable.observed_copy_probs,
        provenance_known=e1_eval_silent.observable.provenance_known,
        prior_pi=e1_eval_silent.observable.prior_pi,
        beta_alpha=e1_eval_silent.observable.beta_alpha,
        beta_beta=e1_eval_silent.observable.beta_beta,
    )

    dataset_manifests["e1_train"] = e1_train.manifest.to_dict()
    dataset_manifests["e1_test_id_seen"] = e1_eval_seen.manifest.to_dict()
    dataset_manifests["e1_test_ood_unseen"] = e1_eval_unseen.manifest.to_dict()
    dataset_manifests["e1_test_shift_silent"] = e1_eval_silent.manifest.to_dict()

    e1_splits = {
        "e1_test_id_seen": (e1_eval_seen.observable, e1_eval_seen.privileged),
        "e1_test_ood_unseen": (e1_eval_unseen.observable, e1_eval_unseen.privileged),
        "e1_test_shift_silent": (e1_eval_silent.observable, e1_eval_silent.privileged),
        "e1_test_shift_recent_m8": (e1_obs_recent, e1_eval_silent.privileged),
    }

    for sname, (obs, priv) in e1_splits.items():
        arrays_to_save[f"{sname}__world_ids"] = obs.world_ids
        arrays_to_save[f"{sname}__y_true"] = priv.y_true
        arrays_to_save[f"{sname}__O1_privileged"] = o1_privileged_predict(obs, priv)[None, :]
        arrays_to_save[f"{sname}__O2_single_world"] = o2_single_world_predict(obs, assume_independent=True)[None, :]
        arrays_to_save[f"{sname}__O3_cross_world"] = o3_cross_world_independent_predict(
            e1_train.observable, e1_train.privileged.y_true, obs, history_conditioning="train_labels_plus_eval_hist"
        )[None, :]
        arrays_to_save[f"{sname}__O4_claims_and_id"] = o4_claims_and_id_predict(
            e1_train.observable, e1_train.privileged.y_true, obs
        )[None, :]

    e1_classical = [
        SmoothedVoteFrequencyPredictor(),
        DawidSkenePredictor(),
        EmpiricalBayesIndependentPredictor(name="B3_EB_indep_bayes"),
        RobustShiftBayesPredictor(drift_prob=0.15, use_clusters=False, name="B6_robust_shift_g15"),
        RobustShiftBayesPredictor(drift_prob=0.30, use_clusters=False, name="B6_robust_shift_g30"),
    ]
    for model in e1_classical:
        tf0 = time.perf_counter()
        model.fit(e1_train.observable, e1_train.privileged.y_true)
        fit_s = time.perf_counter() - tf0
        inf_s = 0.0
        for sname, (obs, _) in e1_splits.items():
            ti0 = time.perf_counter()
            p = model.predict_proba(obs)
            inf_s += time.perf_counter() - ti0
            arrays_to_save[f"{sname}__{model.name}"] = p[None, :]
        _record_cost(f"E1::{model.name}", fit_s=fit_s, inf_s=inf_s, params=model.count_parameters(), neural=model.contains_neural_component)

    e1_neural_specs = [
        ("M1_history_only", "M1_history_only", 0.0),
        ("M1_id_dropout_00", "M1_id_dropout", 0.0),
        ("M1_id_dropout_50", "M1_id_dropout", 0.50),
        ("M1_id_dropout_100", "M1_id_dropout", 1.0),
        ("M1_id_history_gated", "M1_id_history_gated", 0.0),
    ]
    for mname, arch, drop_p in e1_neural_specs:
        fit_tot = 0.0
        inf_tot = 0.0
        n_params = 0
        preds_map: dict[str, list[np.ndarray]] = {sn: [] for sn in e1_splits}
        preds_mean_unk: dict[str, list[np.ndarray]] = {sn: [] for sn in e1_splits}
        preds_marg_unk: dict[str, list[np.ndarray]] = {sn: [] for sn in e1_splits}
        for s in seeds:
            tf0 = time.perf_counter()
            m = TorchEpistemicPredictor(
                arch,
                NeuralTrainConfig(
                    epochs=epochs, batch_size=batch_size, lr=float(tr_cfg["lr"]),
                    weight_decay=float(tr_cfg["weight_decay"]), hidden_dim=int(tr_cfg["hidden_dim"]),
                    seed=s, source_id_dropout=drop_p, device=device,
                ),
                name=mname,
            ).fit(e1_train.observable, e1_train.privileged.y_true)
            fit_tot += time.perf_counter() - tf0
            n_params = m.count_parameters()
            for sname, (obs, _) in e1_splits.items():
                ti0 = time.perf_counter()
                preds_map[sname].append(m.predict_proba(obs, unknown_source_fallback="zero"))
                inf_tot += time.perf_counter() - ti0
                if mname == "M1_id_dropout_00":
                    # R3: Evaluate exact same trained weights with principled deterministic UNK fallbacks
                    preds_mean_unk[sname].append(m.predict_proba(obs, unknown_source_fallback="mean_embedding"))
                    preds_marg_unk[sname].append(
                        m.predict_proba(obs, unknown_source_fallback="marginalize_seen_embeddings")
                    )
        for sname in e1_splits:
            arrays_to_save[f"{sname}__{mname}"] = np.stack(preds_map[sname], axis=0)
            if mname == "M1_id_dropout_00":
                arrays_to_save[f"{sname}__M1_id_dropout_00_mean_unk"] = np.stack(preds_mean_unk[sname], axis=0)
                arrays_to_save[f"{sname}__M1_id_dropout_00_marg_unk"] = np.stack(preds_marg_unk[sname], axis=0)
        _record_cost(
            f"E1::{mname}", fit_s=fit_tot / len(seeds), inf_s=inf_tot / len(seeds),
            params=n_params, neural=True, ens_size=1,
        )

    # ========================== PART B: E2 (Dependent Worlds) ==========================
    e2_base = dict(
        dataset_name=f"{mode_tag}_e2_pool{pool_idx}",
        mode="dependent",
        n_clusters_min=int(e2_cfg["n_clusters_min"]),
        n_clusters_max=int(e2_cfg["n_clusters_max"]),
        cluster_size_min=int(e2_cfg["cluster_size_min"]),
        cluster_size_max=int(e2_cfg["cluster_size_max"]),
        copy_prob_min=float(e2_cfg["copy_prob_min"]),
        copy_prob_max=float(e2_cfg["copy_prob_max"]),
        max_reports_pad=int(e2_cfg["max_reports_pad"]),
        prior_pi=float(e2_cfg["prior_pi"]),
        n_sources=n_sources,
        beta_alpha=float(e2_cfg["beta_alpha"]),
        beta_beta=float(e2_cfg["beta_beta"]),
        history_min=int(e2_cfg["history_min"]),
        history_max=int(e2_cfg["history_max"]),
        mask_hidden_provenance_source_ids=bool(e2_cfg["mask_hidden_provenance_source_ids"]),
    )
    e2_train_obs100 = generate_world_dataset(
        WorldGeneratorConfig(**e2_base, n_worlds=n_train, provenance_visibility="observed"),
        split_name="e2_train_obs100", seed=pool_seed + 10, source_pool=pool_seen,
        world_id_offset=world_id_offset + 60000,
    )
    # Dedicated calibration partition strictly separate from train and test
    e2_cal = generate_world_dataset(
        WorldGeneratorConfig(**e2_base, n_worlds=n_cal, provenance_visibility="observed"),
        split_name="e2_cal_obs100", seed=pool_seed + 11, source_pool=pool_seen,
        world_id_offset=world_id_offset + 90000,
    )
    # Mixed-provenance training dataset matched in total world count n_train
    mix_n = n_train // 5
    mix_parts = [
        generate_world_dataset(
            WorldGeneratorConfig(**e2_base, n_worlds=mix_n, provenance_visibility="observed"),
            split_name="mix_100", seed=pool_seed + 12, source_pool=pool_seen,
            world_id_offset=world_id_offset + 95000,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.75,
            ),
            split_name="mix_75", seed=pool_seed + 13, source_pool=pool_seen,
            world_id_offset=world_id_offset + 95000 + mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="mix_50", seed=pool_seed + 14, source_pool=pool_seen,
            world_id_offset=world_id_offset + 95000 + 2 * mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=mix_n, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.25,
            ),
            split_name="mix_25", seed=pool_seed + 15, source_pool=pool_seen,
            world_id_offset=world_id_offset + 95000 + 3 * mix_n,
        ),
        generate_world_dataset(
            WorldGeneratorConfig(**e2_base, n_worlds=n_train - 4 * mix_n, provenance_visibility="hidden"),
            split_name="mix_00", seed=pool_seed + 16, source_pool=pool_seen,
            world_id_offset=world_id_offset + 95000 + 4 * mix_n,
        ),
    ]
    e2_train_mixed = concat_world_datasets(
        mix_parts, split_name="e2_train_mixed", dataset_name=f"{mode_tag}_e2_pool{pool_idx}"
    )

    noisy_suite = generate_duplication_stress_suite(
        base_n_worlds=n_eval, n_independent_clusters=3,
        copy_counts=(int(e2_cfg["noisy_ood_copy_count"]),),
        copy_prob=float(e2_cfg["noisy_ood_copy_prob"]), seed=pool_seed + 25,
        source_pool=pool_seen, permute_reports=True,
    )
    exact_suite = generate_duplication_stress_suite(
        base_n_worlds=n_eval, n_independent_clusters=3,
        copy_counts=(int(e2_cfg["exact_ood_copy_count"]),),
        copy_prob=1.0, seed=pool_seed + 26,
        source_pool=pool_seen, permute_reports=True,
    )

    e2_eval_datasets = {
        "e2_test_id_vis100": generate_world_dataset(
            WorldGeneratorConfig(**e2_base, n_worlds=n_eval, provenance_visibility="observed"),
            split_name="e2_test_id_vis100", seed=pool_seed + 20, source_pool=pool_seen,
            world_id_offset=world_id_offset + 120000,
        ),
        "e2_test_ood_partial50": generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=n_eval, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="e2_test_ood_partial50", seed=pool_seed + 21, source_pool=pool_seen,
            world_id_offset=world_id_offset + 130000,
        ),
        "e2_test_ood_hidden00": generate_world_dataset(
            WorldGeneratorConfig(**e2_base, n_worlds=n_eval, provenance_visibility="hidden"),
            split_name="e2_test_ood_hidden00", seed=pool_seed + 22, source_pool=pool_seen,
            world_id_offset=world_id_offset + 140000,
        ),
        "e2_test_ood_mnar": generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=n_eval, provenance_visibility="partial",
                provenance_masking_mode="mnar_large_clusters", partial_provenance_keep_prob=0.75,
            ),
            split_name="e2_test_ood_mnar", seed=pool_seed + 23, source_pool=pool_seen,
            world_id_offset=world_id_offset + 150000,
        ),
        "e2_test_ood_misattr20": generate_world_dataset(
            WorldGeneratorConfig(
                **e2_base, n_worlds=n_eval, provenance_visibility="observed",
                misattribute_provenance_prob=0.20,
            ),
            split_name="e2_test_ood_misattr20", seed=pool_seed + 24, source_pool=pool_seen,
            world_id_offset=world_id_offset + 160000,
        ),
        "e2_test_ood_noisy_c080_k16": noisy_suite[int(e2_cfg["noisy_ood_copy_count"])],
        "e2_test_ood_exact_c100_k16": exact_suite[int(e2_cfg["exact_ood_copy_count"])],
    }

    dataset_manifests["e2_train_obs100"] = e2_train_obs100.manifest.to_dict()
    dataset_manifests["e2_cal_obs100"] = e2_cal.manifest.to_dict()
    dataset_manifests["e2_train_mixed"] = e2_train_mixed.manifest.to_dict()
    for sname, sds in e2_eval_datasets.items():
        dataset_manifests[sname] = sds.manifest.to_dict()
        arrays_to_save[f"{sname}__world_ids"] = sds.observable.world_ids
        arrays_to_save[f"{sname}__y_true"] = sds.privileged.y_true
        arrays_to_save[f"{sname}__O1_privileged"] = o1_privileged_predict(sds.observable, sds.privileged)[None, :]
        arrays_to_save[f"{sname}__O2_single_world"] = o2_single_world_predict(
            sds.observable, respect_provenance_known=True
        )[None, :]

    # Small worlds (n <= 6) for exact latent-partition vs classical IS vs single neural vs ensemble
    sw_base = dict(
        dataset_name=f"{mode_tag}_small_pool{pool_idx}",
        mode="dependent",
        n_clusters_min=int(sw_cfg["n_clusters_min"]),
        n_clusters_max=int(sw_cfg["n_clusters_max"]),
        cluster_size_min=int(sw_cfg["cluster_size_min"]),
        cluster_size_max=int(sw_cfg["cluster_size_max"]),
        copy_prob_min=float(sw_cfg["copy_prob"]),
        copy_prob_max=float(sw_cfg["copy_prob"]),
        max_reports_pad=int(sw_cfg["max_reports_pad"]),
        prior_pi=float(e2_cfg["prior_pi"]),
        n_sources=n_sources,
        beta_alpha=float(e2_cfg["beta_alpha"]),
        beta_beta=float(e2_cfg["beta_beta"]),
        history_min=int(e2_cfg["history_min"]),
        history_max=int(e2_cfg["history_max"]),
        mask_hidden_provenance_source_ids=True,
    )
    small_eval_datasets = {
        "small_vis100": generate_world_dataset(
            WorldGeneratorConfig(**sw_base, n_worlds=n_small, provenance_visibility="observed"),
            split_name="small_vis100", seed=pool_seed + 40, source_pool=pool_seen,
            world_id_offset=world_id_offset + 180000,
        ),
        "small_vis50": generate_world_dataset(
            WorldGeneratorConfig(
                **sw_base, n_worlds=n_small, provenance_visibility="partial",
                provenance_masking_mode="mcar", partial_provenance_keep_prob=0.50,
            ),
            split_name="small_vis50", seed=pool_seed + 41, source_pool=pool_seen,
            world_id_offset=world_id_offset + 185000,
        ),
        "small_vis00": generate_world_dataset(
            WorldGeneratorConfig(**sw_base, n_worlds=n_small, provenance_visibility="hidden"),
            split_name="small_vis00", seed=pool_seed + 42, source_pool=pool_seen,
            world_id_offset=world_id_offset + 190000,
        ),
    }
    for sname, sds in small_eval_datasets.items():
        dataset_manifests[sname] = sds.manifest.to_dict()
        arrays_to_save[f"{sname}__world_ids"] = sds.observable.world_ids
        arrays_to_save[f"{sname}__y_true"] = sds.privileged.y_true
        t_ex = time.perf_counter()
        p_ex, meta_ex = exact_latent_provenance_batch(
            sds.observable, copy_prob_prior=float(sw_cfg["copy_prob"]), crp_theta=float(sw_cfg["crp_theta"])
        )
        ex_rt = time.perf_counter() - t_ex
        arrays_to_save[f"{sname}__O4_latent_partition_exact"] = p_ex[None, :]
        arrays_to_save[f"{sname}__O2_single_world"] = o2_single_world_predict(
            sds.observable, respect_provenance_known=True
        )[None, :]
        _record_cost(
            f"SMALL::{sname}::O4_latent_partition_exact", fit_s=0.0, inf_s=ex_rt, params=0,
            neural=False, mean_parts=float(np.mean(meta_ex["n_consistent_partitions"])),
        )

    # Purely classical E2 comparators (contains_neural_component == False)
    n_is = int(e2_cfg["approx_is_samples"])
    e2_classical = [
        EmpiricalBayesIndependentPredictor(name="B4_indep_bayes"),
        ClassicalClusterBayesPredictor(name="B5_classical_cluster_bayes", fit_copy_prob=False),
        ClassicalClusterBayesPredictor(name="B5_fitted_copy_cluster_bayes", fit_copy_prob=True),
        ApproxPartitionBayesPredictor(
            n_samples=n_is, crp_theta=float(e2_cfg["crp_theta"]), fit_copy_prob=False,
            seed=pool_seed, name=f"B5_approx_partition_is{n_is}",
        ),
        HybridFallbackClusterPredictor(
            ClassicalClusterBayesPredictor(fit_copy_prob=False),
            RobustShiftBayesPredictor(drift_prob=0.30, use_clusters=False),
            mode="interpolate_logodds",
            name="B5_B6_pure_classical_fallback",
        ),
        RobustShiftBayesPredictor(drift_prob=0.15, use_clusters=True, name="B6_robust_shift_g15"),
    ]
    for model in e2_classical:
        assert not model.contains_neural_component
        tf0 = time.perf_counter()
        model.fit(e2_train_obs100.observable, e2_train_obs100.privileged.y_true)
        fit_s = time.perf_counter() - tf0
        inf_s = 0.0
        for sname, sds in e2_eval_datasets.items():
            ti0 = time.perf_counter()
            p = model.predict_proba(sds.observable)
            inf_s += time.perf_counter() - ti0
            arrays_to_save[f"{sname}__{model.name}"] = p[None, :]
        _record_cost(
            f"E2::{model.name}", fit_s=fit_s, inf_s=inf_s, params=model.count_parameters(),
            neural=False,
            mean_parts=float(np.mean(model.last_partitions_evaluated)) if isinstance(model, ApproxPartitionBayesPredictor) else 1.0,
            mean_ess=float(np.mean(model.last_ess)) if isinstance(model, ApproxPartitionBayesPredictor) and model.last_ess.size > 0 else None,
        )
        for sname, sds in small_eval_datasets.items():
            ti0 = time.perf_counter()
            p = model.predict_proba(sds.observable)
            rt = time.perf_counter() - ti0
            arrays_to_save[f"{sname}__{model.name}"] = p[None, :]
            _record_cost(
                f"SMALL::{sname}::{model.name}", fit_s=fit_s, inf_s=rt, params=model.count_parameters(),
                neural=False,
                mean_parts=float(np.mean(model.last_partitions_evaluated)) if isinstance(model, ApproxPartitionBayesPredictor) else 1.0,
                mean_ess=float(np.mean(model.last_ess)) if isinstance(model, ApproxPartitionBayesPredictor) and model.last_ess.size > 0 else None,
            )

    # Neural & Hybrid E2 models (seeded across ALL S seeds; single-model and ensemble saved separately!)
    e2_neural_train_map = {
        "M1_history_only": ("M1_history_only", e2_train_mixed),
        "M2_cluster_aware": ("M2_cluster_aware", e2_train_obs100),
        "M2_mixed_provenance": ("M2_mixed_provenance", e2_train_mixed),
    }
    fitted_by_name: dict[str, list[TorchEpistemicPredictor]] = {k: [] for k in e2_neural_train_map}
    temp_by_seed: list[float] = []

    for mname, (arch, tr_ds) in e2_neural_train_map.items():
        fit_tot = 0.0
        inf_tot = 0.0
        n_params = 0
        preds_e2: dict[str, list[np.ndarray]] = {sn: [] for sn in e2_eval_datasets}
        preds_temp: dict[str, list[np.ndarray]] = {sn: [] for sn in e2_eval_datasets}
        preds_sw: dict[str, list[np.ndarray]] = {sn: [] for sn in small_eval_datasets}
        inf_sw: dict[str, float] = {sn: 0.0 for sn in small_eval_datasets}

        for s in seeds:
            tf0 = time.perf_counter()
            m = TorchEpistemicPredictor(
                arch,
                NeuralTrainConfig(
                    epochs=epochs, batch_size=batch_size, lr=float(tr_cfg["lr"]),
                    weight_decay=float(tr_cfg["weight_decay"]), hidden_dim=int(tr_cfg["hidden_dim"]),
                    seed=s, device=device,
                ),
                name=mname,
            ).fit(tr_ds.observable, tr_ds.privileged.y_true)
            fit_tot += time.perf_counter() - tf0
            n_params = m.count_parameters()
            fitted_by_name[mname].append(m)

            # Calibration-split temperature scaling strictly for M2_cluster_aware
            t_hat = 1.0
            if mname == "M2_cluster_aware":
                p_cal = m.predict_proba(e2_cal.observable)
                t_hat = float(fit_temperature_scaling(e2_cal.privileged.y_true, p_cal))
                temp_by_seed.append(t_hat)

            for sname, sds in e2_eval_datasets.items():
                ti0 = time.perf_counter()
                p = m.predict_proba(sds.observable)
                inf_tot += time.perf_counter() - ti0
                preds_e2[sname].append(p)
                if mname == "M2_cluster_aware":
                    preds_temp[sname].append(apply_temperature_scaling(p, t_hat))

            for sname, sds in small_eval_datasets.items():
                ti0 = time.perf_counter()
                preds_sw[sname].append(m.predict_proba(sds.observable))
                inf_sw[sname] += time.perf_counter() - ti0

        for sname in e2_eval_datasets:
            arr = np.stack(preds_e2[sname], axis=0)
            arrays_to_save[f"{sname}__{mname}"] = arr
            if mname == "M2_cluster_aware":
                arrays_to_save[f"{sname}__M2_temp_scaled"] = np.stack(preds_temp[sname], axis=0)
            if mname in ("M2_cluster_aware", "M2_mixed_provenance"):
                # Ensemble reported STRICTLY SEPARATELY from single-seed models
                ens_arr = np.mean(arr[: len(ens_seeds)], axis=0, keepdims=True)
                arrays_to_save[f"{sname}__{mname}_ens{len(ens_seeds)}"] = ens_arr

        _record_cost(
            f"E2::{mname}", fit_s=fit_tot / len(seeds), inf_s=inf_tot / len(seeds),
            params=n_params, neural=True, ens_size=1,
        )
        if mname in ("M2_cluster_aware", "M2_mixed_provenance"):
            _record_cost(
                f"E2::{mname}_ens{len(ens_seeds)}",
                fit_s=(fit_tot / len(seeds)) * len(ens_seeds),
                inf_s=(inf_tot / len(seeds)) * len(ens_seeds),
                params=n_params * len(ens_seeds),
                neural=True,
                ens_size=len(ens_seeds),
            )

        for sname in small_eval_datasets:
            arr_sw = np.stack(preds_sw[sname], axis=0)
            arrays_to_save[f"{sname}__{mname}"] = arr_sw
            _record_cost(
                f"SMALL::{sname}::{mname}", fit_s=fit_tot / len(seeds),
                inf_s=inf_sw[sname] / len(seeds), params=n_params, neural=True, ens_size=1,
            )
            if mname == "M2_mixed_provenance":
                ens_sw = np.mean(arr_sw[: len(ens_seeds)], axis=0, keepdims=True)
                arrays_to_save[f"{sname}__{mname}_ens{len(ens_seeds)}"] = ens_sw
                _record_cost(
                    f"SMALL::{sname}::{mname}_ens{len(ens_seeds)}",
                    fit_s=(fit_tot / len(seeds)) * len(ens_seeds),
                    inf_s=(inf_sw[sname] / len(seeds)) * len(ens_seeds),
                    params=n_params * len(ens_seeds),
                    neural=True,
                    ens_size=len(ens_seeds),
                )

    # Mandatory Hybrid Classical-Neural Fallback (B5 + M1_history_only) seeded across ALL S seeds!
    b5_fitted = ClassicalClusterBayesPredictor(fit_copy_prob=False).fit(
        e2_train_obs100.observable, e2_train_obs100.privileged.y_true
    )
    hyb_preds: dict[str, list[np.ndarray]] = {sn: [] for sn in e2_eval_datasets}
    for s_idx, m1_model in enumerate(fitted_by_name["M1_history_only"]):
        hyb = HybridFallbackClusterPredictor(
            b5_fitted, m1_model, mode="interpolate_logodds", name="B5_M1_fallback_hybrid"
        )
        assert hyb.contains_neural_component is True
        for sname, sds in e2_eval_datasets.items():
            hyb_preds[sname].append(hyb.predict_proba(sds.observable))
        if s_idx == 0:
            _record_cost(
                "E2::B5_M1_fallback_hybrid",
                fit_s=model_costs["E2::B5_classical_cluster_bayes"]["fit_seconds"]
                + model_costs["E2::M1_history_only"]["fit_seconds"],
                inf_s=model_costs["E2::B5_classical_cluster_bayes"]["inference_seconds"]
                + model_costs["E2::M1_history_only"]["inference_seconds"],
                params=hyb.count_parameters(),
                neural=True,
                ens_size=1,
            )
    for sname in e2_eval_datasets:
        arrays_to_save[f"{sname}__B5_M1_fallback_hybrid"] = np.stack(hyb_preds[sname], axis=0)

    np.savez_compressed(npz_file, **arrays_to_save)
    pool_rt = time.perf_counter() - t_pool
    peak_vram = (
        float(torch.cuda.max_memory_allocated()) / (1024**2)
        if (device == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    meta = {
        "status": "completed",
        "pool_idx": pool_idx,
        "pool_seed": pool_seed,
        "mode": mode_tag,
        "config_sha256": config_sha256,
        "device": device,
        "hardware": _collect_hardware_info(device),
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": float(tr_cfg["lr"]),
            "weight_decay": float(tr_cfg["weight_decay"]),
            "hidden_dim": int(tr_cfg["hidden_dim"]),
        },
        "n_train": n_train,
        "n_cal": n_cal,
        "n_eval": n_eval,
        "n_small": n_small,
        "seeds": seeds,
        "ensemble_seeds": ens_seeds,
        "fitted_temperatures_m2_cal": temp_by_seed,
        "dataset_manifests": dataset_manifests,
        "model_costs": model_costs,
        "peak_rss_mb": _peak_rss_mb(),
        "peak_vram_mb": peak_vram,
        "runtime_seconds": pool_rt,
        "gpu_hours_used": (pool_rt / 3600.0) if device == "cuda" else 0.0,
    }
    manifest_file.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Confirmatory Runner v3.1 (EPISTEMIC-LOCKED-EVALUATION-004)")
    parser.add_argument(
        "--mode",
        choices=["dev-smoke", "benchmark-device", "locked-confirmatory"],
        default="dev-smoke",
        help="Execution mode (default: dev-smoke; locked-confirmatory requires explicit dual-factor release).",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pool", default="all", help="Pool index (0, 1, 2) or 'all'.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--release-locked-confirmatory",
        action="store_true",
        help="Required CLI authorization flag for locked confirmatory execution.",
    )
    args = parser.parse_args()

    cfg, cfg_sha = load_confirmatory_config(args.config)
    resolved_dev = str(resolve_device(args.device))

    if args.mode == "benchmark-device":
        out_dir = args.out_dir or Path("results/DEV-DEVICE-BENCHMARK-V3")
        res = run_device_benchmark(cfg, out_dir)
        print(f"[benchmark-device] Saved to {out_dir / 'device_benchmark.json'} | cuda={res['cuda_info']['cuda_available']}")
        return

    if args.mode == "locked-confirmatory":
        verify_locked_release_authorization(cfg, cli_release_flag=args.release_locked_confirmatory)
        pool_seeds = [int(s) for s in cfg["locked_release_guard"]["pool_seeds"]]
        n_train = int(cfg["confirmatory"]["n_train"])
        n_cal = int(cfg["confirmatory"]["n_cal"])
        n_eval = int(cfg["confirmatory"]["n_eval"])
        n_small = int(cfg["confirmatory"]["n_small"])
        seeds = [int(s) for s in cfg["confirmatory"]["seeds"]]
        epochs = int(cfg["training"]["epochs"])
        batch_size = int(cfg["training"]["batch_size"])
        out_dir = args.out_dir or Path("results/CONFIRMATORY-003-LOCKED")
        base_offset = int(cfg["locked_release_guard"]["world_id_base_offset"])
        stride = int(cfg["locked_release_guard"]["world_id_pool_stride"])
        epistemic_label = "CONFIRMATORY RESULT (Locked Splits - EPISTEMIC-LOCKED-EVALUATION-004)"
        exp_id = "CONFIRMATORY-003-LOCKED"
    else:
        ds_cfg = cfg["dev_smoke"]
        pool_seeds = [int(s) for s in ds_cfg["pool_seeds"]]
        n_train = int(ds_cfg["n_train"])
        n_cal = int(ds_cfg["n_cal"])
        n_eval = int(ds_cfg["n_eval"])
        n_small = int(ds_cfg["n_small"])
        seeds = [int(s) for s in ds_cfg["seeds"]]
        epochs = int(ds_cfg["epochs"])
        batch_size = int(ds_cfg["batch_size"])
        out_dir = args.out_dir or Path("results/DEV-SMOKE-CONFIRMATORY-V3")
        base_offset = 700000
        stride = 200000
        epistemic_label = "DEV-ONLY SMOKE CHECK (Zero Locked Data Accessed)"
        exp_id = "DEV-SMOKE-CONFIRMATORY-V3"

    selected_pools = list(range(len(pool_seeds))) if args.pool == "all" else [int(args.pool)]
    for p_idx in selected_pools:
        meta = _run_single_pool(
            pool_idx=p_idx,
            pool_seed=pool_seeds[p_idx],
            cfg=cfg,
            config_sha256=cfg_sha,
            n_train=n_train,
            n_cal=n_cal,
            n_eval=n_eval,
            n_small=n_small,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            device=resolved_dev,
            pool_out_dir=out_dir / f"pool_{p_idx}",
            world_id_offset=base_offset + p_idx * stride,
            mode_tag=args.mode,
        )
        print(f"[{exp_id}] Completed pool {p_idx} in {meta['runtime_seconds']:.1f}s (device={resolved_dev})")

    # Merge all completed pool checkpoints on disk so pool-by-pool resumption preserves full state
    all_completed_metas: list[dict[str, Any]] = []
    for pdir in sorted(out_dir.glob("pool_*")):
        mfile = pdir / "pool_metadata.json"
        if mfile.exists():
            all_completed_metas.append(json.loads(mfile.read_text(encoding="utf-8")))
    completed_indices = sorted(int(m["pool_idx"]) for m in all_completed_metas)
    tot_rt = float(sum(float(m.get("runtime_seconds", 0.0)) for m in all_completed_metas))
    tot_gpu_hrs = float(sum(float(m.get("gpu_hours_used", 0.0)) for m in all_completed_metas))

    run_manifest = {
        "experiment_id": exp_id,
        "protocol_version": str(cfg.get("protocol_version", "3.1")),
        "mode": args.mode,
        "epistemic_label": epistemic_label,
        "config_path": str(args.config),
        "config_sha256": cfg_sha,
        "device": resolved_dev,
        "hardware": _collect_hardware_info(resolved_dev),
        "pools_completed": completed_indices,
        "n_pools_total": len(pool_seeds),
        "all_pools_complete": len(completed_indices) == len(pool_seeds),
        "total_runtime_seconds": tot_rt,
        "total_gpu_hours_used": tot_gpu_hrs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.mode == "locked-confirmatory":
        append_experiment_record(
            experiment_id=exp_id,
            status="completed" if run_manifest["all_pools_complete"] else "partial",
            epistemic_label=epistemic_label,
            config={"config_sha256": cfg_sha, "pools": completed_indices, "device": resolved_dev},
            dataset_manifests={f"pool_{m['pool_idx']}": m["dataset_manifests"] for m in all_completed_metas},
            aggregate_metrics={
                "n_pools_completed": len(completed_indices),
                "total_gpu_hours_used": tot_gpu_hrs,
            },
            runtime_seconds=tot_rt,
            seed=seeds,
            artifacts={"run_dir": str(out_dir), "run_manifest": str(out_dir / "run_manifest.json")},
        )


if __name__ == "__main__":
    main()
