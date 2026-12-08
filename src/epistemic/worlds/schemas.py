"""Core data structures for EPISTEMIC synthetic worlds and anti-leakage boundaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SourcePool:
    """Population of information sources with privileged latent reliabilities."""

    pool_name: str
    source_ids: np.ndarray  # shape (S,), int64
    true_reliabilities: np.ndarray  # shape (S,), float64 in [0, 1]
    beta_alpha: float
    beta_beta: float

    def __post_init__(self) -> None:
        if self.source_ids.ndim != 1 or self.true_reliabilities.ndim != 1:
            raise ValueError("source_ids and true_reliabilities must be 1D arrays.")
        if len(self.source_ids) != len(self.true_reliabilities):
            raise ValueError("source_ids and true_reliabilities must have equal length.")
        if np.any((self.true_reliabilities < 0.0) | (self.true_reliabilities > 1.0)):
            raise ValueError("true_reliabilities must lie in [0, 1].")


@dataclass(frozen=True)
class ObservableBatch:
    """Observable-only batch passed to learned and classical predictors.

    Structurally excludes latent ground truth Y, true reliabilities r_i / q_j,
    unobserved cluster assignments, and latent shared observations Z_j.
    """

    world_ids: np.ndarray  # (W,) int64
    claims: np.ndarray  # (W, N) int8 in {0, 1}
    mask: np.ndarray  # (W, N) bool, True where report slot is valid
    source_ids: np.ndarray  # (W, N) int64, -1 when masked or hidden
    history_correct: np.ndarray  # (W, N) float32, k_i >= 0
    history_total: np.ndarray  # (W, N) float32, m_i >= k_i
    observed_cluster_ids: np.ndarray  # (W, N) int64, >=0 for valid reports, -1 when masked
    observed_copy_probs: np.ndarray  # (W, N) float32 in [0.5, 1.0]
    provenance_known: np.ndarray  # (W, N) bool
    prior_pi: float
    beta_alpha: float
    beta_beta: float

    @property
    def n_worlds(self) -> int:
        return int(self.claims.shape[0])

    @property
    def max_reports(self) -> int:
        return int(self.claims.shape[1])

    def slice_worlds(self, indices: np.ndarray | slice) -> ObservableBatch:
        return ObservableBatch(
            world_ids=self.world_ids[indices],
            claims=self.claims[indices],
            mask=self.mask[indices],
            source_ids=self.source_ids[indices],
            history_correct=self.history_correct[indices],
            history_total=self.history_total[indices],
            observed_cluster_ids=self.observed_cluster_ids[indices],
            observed_copy_probs=self.observed_copy_probs[indices],
            provenance_known=self.provenance_known[indices],
            prior_pi=self.prior_pi,
            beta_alpha=self.beta_alpha,
            beta_beta=self.beta_beta,
        )


@dataclass(frozen=True)
class PrivilegedBatch:
    """Privileged simulator state used ONLY for exact oracle reference and evaluation."""

    world_ids: np.ndarray  # (W,) int64
    y_true: np.ndarray  # (W,) int8 in {0, 1}
    true_reliabilities: np.ndarray  # (W, N) float64, r_i (indep) or q_{j(i)} (dep)
    true_cluster_ids: np.ndarray  # (W, N) int64, -1 when masked
    true_copy_probs: np.ndarray  # (W, N) float64, c_{j,l}
    latent_z: np.ndarray  # (W, N) int8, Z_{j(i)}
    true_prior_pi: float

    def slice_worlds(self, indices: np.ndarray | slice) -> PrivilegedBatch:
        return PrivilegedBatch(
            world_ids=self.world_ids[indices],
            y_true=self.y_true[indices],
            true_reliabilities=self.true_reliabilities[indices],
            true_cluster_ids=self.true_cluster_ids[indices],
            true_copy_probs=self.true_copy_probs[indices],
            latent_z=self.latent_z[indices],
            true_prior_pi=self.true_prior_pi,
        )


@dataclass(frozen=True)
class DatasetManifest:
    """Reproducible metadata manifest for a generated dataset split."""

    dataset_name: str
    split_name: str
    generator_version: str
    seed: int
    n_worlds: int
    max_reports: int
    world_id_range: tuple[int, int]
    source_pool_name: str
    n_sources: int
    config: dict[str, Any]
    sha256: str
    locked: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")


@dataclass(frozen=True)
class WorldDataset:
    """Complete dataset split pairing ObservableBatch, PrivilegedBatch, and manifest."""

    split_name: str
    observable: ObservableBatch
    privileged: PrivilegedBatch
    manifest: DatasetManifest

    def save(self, directory: str | Path) -> Path:
        """Persist arrays to NPZ and metadata to JSON manifest."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{self.split_name}.npz"
        manifest_path = out_dir / f"{self.split_name}_manifest.json"
        np.savez_compressed(
            npz_path,
            obs_world_ids=self.observable.world_ids,
            obs_claims=self.observable.claims,
            obs_mask=self.observable.mask,
            obs_source_ids=self.observable.source_ids,
            obs_history_correct=self.observable.history_correct,
            obs_history_total=self.observable.history_total,
            obs_cluster_ids=self.observable.observed_cluster_ids,
            obs_copy_probs=self.observable.observed_copy_probs,
            obs_provenance_known=self.observable.provenance_known,
            obs_prior_pi=np.array(self.observable.prior_pi, dtype=np.float64),
            obs_beta_alpha=np.array(self.observable.beta_alpha, dtype=np.float64),
            obs_beta_beta=np.array(self.observable.beta_beta, dtype=np.float64),
            priv_world_ids=self.privileged.world_ids,
            priv_y_true=self.privileged.y_true,
            priv_true_reliabilities=self.privileged.true_reliabilities,
            priv_true_cluster_ids=self.privileged.true_cluster_ids,
            priv_true_copy_probs=self.privileged.true_copy_probs,
            priv_latent_z=self.privileged.latent_z,
            priv_true_prior_pi=np.array(self.privileged.true_prior_pi, dtype=np.float64),
        )
        self.manifest.save_json(manifest_path)
        return npz_path

    @classmethod
    def load(cls, directory: str | Path, split_name: str) -> WorldDataset:
        """Load a previously serialized WorldDataset and verify its SHA-256 hash."""
        in_dir = Path(directory)
        npz_path = in_dir / f"{split_name}.npz"
        manifest_path = in_dir / f"{split_name}_manifest.json"
        raw = json.loads(manifest_path.read_text())
        raw["world_id_range"] = tuple(raw["world_id_range"])
        manifest = DatasetManifest(**raw)
        with np.load(npz_path) as data:
            observable = ObservableBatch(
                world_ids=data["obs_world_ids"],
                claims=data["obs_claims"],
                mask=data["obs_mask"],
                source_ids=data["obs_source_ids"],
                history_correct=data["obs_history_correct"],
                history_total=data["obs_history_total"],
                observed_cluster_ids=data["obs_cluster_ids"],
                observed_copy_probs=data["obs_copy_probs"],
                provenance_known=data["obs_provenance_known"],
                prior_pi=float(data["obs_prior_pi"]),
                beta_alpha=float(data["obs_beta_alpha"]),
                beta_beta=float(data["obs_beta_beta"]),
            )
            privileged = PrivilegedBatch(
                world_ids=data["priv_world_ids"],
                y_true=data["priv_y_true"],
                true_reliabilities=data["priv_true_reliabilities"],
                true_cluster_ids=data["priv_true_cluster_ids"],
                true_copy_probs=data["priv_true_copy_probs"],
                latent_z=data["priv_latent_z"],
                true_prior_pi=float(data["priv_true_prior_pi"]),
            )
        recomputed = compute_dataset_hash(observable, privileged, manifest.config)
        if recomputed != manifest.sha256:
            raise ValueError(
                f"Dataset hash mismatch for {split_name}: expected {manifest.sha256}, got {recomputed}"
            )
        return cls(
            split_name=split_name,
            observable=observable,
            privileged=privileged,
            manifest=manifest,
        )


def compute_dataset_hash(
    observable: ObservableBatch,
    privileged: PrivilegedBatch,
    config: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 hash over arrays and generator config."""
    h = hashlib.sha256()
    h.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for arr in (
        observable.world_ids,
        observable.claims,
        observable.mask,
        observable.source_ids,
        observable.history_correct,
        observable.history_total,
        observable.observed_cluster_ids,
        observable.observed_copy_probs,
        observable.provenance_known,
        privileged.y_true,
        privileged.true_reliabilities,
        privileged.true_cluster_ids,
        privileged.true_copy_probs,
        privileged.latent_z,
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()
