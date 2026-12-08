"""Determinism, serialization, and anti-leakage boundary tests for synthetic world generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch, WorldDataset


def test_deterministic_reproducibility_and_serialization(tmp_path: Path) -> None:
    cfg = WorldGeneratorConfig(
        dataset_name="repro_test",
        mode="dependent",
        n_worlds=120,
        n_clusters_min=2,
        n_clusters_max=4,
        cluster_size_min=1,
        cluster_size_max=4,
        copy_prob_min=0.8,
        copy_prob_max=1.0,
        provenance_visibility="partial",
    )
    ds1 = generate_world_dataset(cfg, split_name="dev", seed=42)
    ds2 = generate_world_dataset(cfg, split_name="dev", seed=42)
    assert ds1.manifest.sha256 == ds2.manifest.sha256
    assert np.array_equal(ds1.observable.claims, ds2.observable.claims)
    assert np.array_equal(ds1.privileged.y_true, ds2.privileged.y_true)

    ds1.save(tmp_path)
    loaded = WorldDataset.load(tmp_path, "dev")
    assert loaded.manifest.sha256 == ds1.manifest.sha256
    assert np.array_equal(loaded.observable.claims, ds1.observable.claims)
    assert np.array_equal(loaded.privileged.true_reliabilities, ds1.privileged.true_reliabilities)


def test_disjoint_splits_and_unseen_source_pools() -> None:
    pool_seen = create_source_pool("seen", n_sources=32, seed=101, id_offset=0)
    pool_unseen = create_source_pool("unseen", n_sources=32, seed=202, id_offset=1000)
    assert set(pool_seen.source_ids.tolist()).isdisjoint(set(pool_unseen.source_ids.tolist()))

    cfg = WorldGeneratorConfig(dataset_name="split_check", mode="independent", n_worlds=200)
    ds_train = generate_world_dataset(cfg, "train", seed=1, source_pool=pool_seen, world_id_offset=0)
    ds_dev = generate_world_dataset(cfg, "dev", seed=1, source_pool=pool_seen, world_id_offset=200)
    ds_ood = generate_world_dataset(cfg, "dev_ood", seed=1, source_pool=pool_unseen, world_id_offset=400)

    assert set(ds_train.observable.world_ids.tolist()).isdisjoint(ds_dev.observable.world_ids.tolist())
    assert set(ds_dev.observable.world_ids.tolist()).isdisjoint(ds_ood.observable.world_ids.tolist())
    assert not np.array_equal(ds_train.privileged.y_true, ds_dev.privileged.y_true)


def test_observable_batch_excludes_privileged_fields() -> None:
    # Structural firewall check: ObservableBatch must never expose latent truth or true reliabilities
    forbidden = {"y_true", "true_reliabilities", "true_cluster_ids", "true_copy_probs", "latent_z"}
    obs_fields = set(ObservableBatch.__dataclass_fields__.keys())
    assert obs_fields.isdisjoint(forbidden)


def test_history_independent_of_target_y() -> None:
    # Statistical check: conditional on source reliability, history k/m has zero correlation with Y
    pool = create_source_pool("const_pool", n_sources=16, seed=7, reliability_mode="homogeneous", homogeneous_r=0.75)
    cfg = WorldGeneratorConfig(
        dataset_name="leak_check",
        mode="independent",
        n_worlds=2000,
        n_reports_min=6,
        n_reports_max=6,
        history_min=20,
        history_max=20,
    )
    ds = generate_world_dataset(cfg, "check", seed=7, source_pool=pool)
    mean_hist_rate = np.mean(ds.observable.history_correct / ds.observable.history_total, axis=1)
    corr = float(np.corrcoef(mean_hist_rate, ds.privileged.y_true)[0, 1])
    assert abs(corr) < 0.08
