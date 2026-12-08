"""Deterministic synthetic epistemic-world generator supporting independent and dependent regimes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from epistemic.worlds.schemas import (
    DatasetManifest,
    ObservableBatch,
    PrivilegedBatch,
    SourcePool,
    WorldDataset,
    compute_dataset_hash,
)

GENERATOR_VERSION = "0.1.0"


@dataclass(frozen=True)
class WorldGeneratorConfig:
    """Configuration for synthetic epistemic-world dataset generation."""

    dataset_name: str = "epistemic_default"
    mode: Literal["independent", "dependent"] = "independent"
    n_worlds: int = 1000
    n_reports_min: int = 8
    n_reports_max: int = 8
    prior_pi: float = 0.5
    assumed_prior_pi: float | None = None  # If set, differs from true prior_pi (prior shift!)
    n_sources: int = 32
    beta_alpha: float = 2.0
    beta_beta: float = 1.5
    reliability_mode: Literal["beta", "homogeneous", "adversarial_mix"] = "beta"
    homogeneous_r: float = 0.75
    reliability_shift_delta: float = 0.0  # Shift deployed true r_i relative to historical r_i
    history_min: int = 0
    history_max: int = 25
    # Dependent-world parameters
    n_clusters_min: int = 2
    n_clusters_max: int = 4
    cluster_size_min: int = 1
    cluster_size_max: int = 6
    copy_prob_min: float = 1.0
    copy_prob_max: float = 1.0
    provenance_visibility: Literal["observed", "partial", "hidden"] = "observed"
    partial_provenance_keep_prob: float = 0.5
    max_reports_pad: int | None = None
    locked: bool = False
    # AUDIT-002 extensions (omitted from to_dict() when at legacy defaults to preserve FOUNDATION-001 hashes)
    provenance_masking_mode: Literal["legacy_keep_origin", "mcar", "mnar_large_clusters"] = (
        "legacy_keep_origin"
    )
    mask_hidden_provenance_source_ids: bool = False
    independent_cluster_histories: bool = False
    misattribute_provenance_prob: float = 0.0
    history_persistence_mode: Literal["per_world_fresh", "persistent_fixed"] = "per_world_fresh"

    def to_dict(self) -> dict:
        d = asdict(self)
        legacy_defaults = {
            "provenance_masking_mode": "legacy_keep_origin",
            "mask_hidden_provenance_source_ids": False,
            "independent_cluster_histories": False,
            "misattribute_provenance_prob": 0.0,
            "history_persistence_mode": "per_world_fresh",
        }
        for k, default_val in legacy_defaults.items():
            if d[k] == default_val:
                del d[k]
        return d


def _derive_rng(seed: int, salt: str) -> np.random.Generator:
    """Deterministically derive an isolated numpy Generator from (seed, salt)."""
    salt_ints = [ord(c) for c in salt]
    seq = np.random.SeedSequence([seed, *salt_ints])
    return np.random.default_rng(seq)


def create_source_pool(
    pool_name: str,
    n_sources: int,
    seed: int,
    beta_alpha: float = 2.0,
    beta_beta: float = 1.5,
    reliability_mode: Literal["beta", "homogeneous", "adversarial_mix"] = "beta",
    homogeneous_r: float = 0.75,
    id_offset: int = 0,
) -> SourcePool:
    """Generate a deterministic population of information sources."""
    rng = _derive_rng(seed, f"source_pool:{pool_name}")
    source_ids = np.arange(id_offset, id_offset + n_sources, dtype=np.int64)
    if reliability_mode == "beta":
        reliabilities = rng.beta(beta_alpha, beta_beta, size=n_sources).astype(np.float64)
    elif reliability_mode == "homogeneous":
        reliabilities = np.full(n_sources, homogeneous_r, dtype=np.float64)
    elif reliability_mode == "adversarial_mix":
        # Structured mix: 45% reliable (0.8-0.95), 25% neutral (0.45-0.55), 30% inverted (0.05-0.25)
        n_rel = int(round(0.45 * n_sources))
        n_neu = int(round(0.25 * n_sources))
        n_inv = n_sources - n_rel - n_neu
        reliabilities = np.concatenate(
            [
                rng.uniform(0.80, 0.95, size=n_rel),
                rng.uniform(0.45, 0.55, size=n_neu),
                rng.uniform(0.05, 0.25, size=n_inv),
            ]
        )
        rng.shuffle(reliabilities)
    else:
        raise ValueError(f"Unknown reliability_mode: {reliability_mode}")

    return SourcePool(
        pool_name=pool_name,
        source_ids=source_ids,
        true_reliabilities=reliabilities,
        beta_alpha=beta_alpha,
        beta_beta=beta_beta,
    )


def generate_world_dataset(
    config: WorldGeneratorConfig,
    split_name: str,
    seed: int,
    source_pool: SourcePool | None = None,
    world_id_offset: int = 0,
) -> WorldDataset:
    """Generate a deterministic WorldDataset split with zero target-to-history leakage."""
    if source_pool is None:
        source_pool = create_source_pool(
            pool_name=f"{config.dataset_name}:{split_name}",
            n_sources=config.n_sources,
            seed=seed,
            beta_alpha=config.beta_alpha,
            beta_beta=config.beta_beta,
            reliability_mode=config.reliability_mode,
            homogeneous_r=config.homogeneous_r,
        )

    rng = _derive_rng(seed, f"worlds:{config.dataset_name}:{split_name}")
    n_worlds = config.n_worlds

    if config.mode == "independent":
        max_n = (
            config.max_reports_pad
            if config.max_reports_pad is not None
            else config.n_reports_max
        )
        if config.n_reports_max > len(source_pool.source_ids):
            raise ValueError(
                f"n_reports_max ({config.n_reports_max}) exceeds pool size ({len(source_pool.source_ids)})."
            )
    else:
        max_n = (
            config.max_reports_pad
            if config.max_reports_pad is not None
            else config.n_clusters_max * config.cluster_size_max
        )

    world_ids = np.arange(world_id_offset, world_id_offset + n_worlds, dtype=np.int64)
    y_true = (rng.random(n_worlds) < config.prior_pi).astype(np.int8)

    claims = np.zeros((n_worlds, max_n), dtype=np.int8)
    mask = np.zeros((n_worlds, max_n), dtype=bool)
    source_ids = np.full((n_worlds, max_n), -1, dtype=np.int64)
    history_correct = np.zeros((n_worlds, max_n), dtype=np.float32)
    history_total = np.zeros((n_worlds, max_n), dtype=np.float32)
    observed_cluster_ids = np.full((n_worlds, max_n), -1, dtype=np.int64)
    observed_copy_probs = np.ones((n_worlds, max_n), dtype=np.float32)
    provenance_known = np.zeros((n_worlds, max_n), dtype=bool)

    true_reliabilities = np.full((n_worlds, max_n), 0.5, dtype=np.float64)
    true_cluster_ids = np.full((n_worlds, max_n), -1, dtype=np.int64)
    true_copy_probs = np.ones((n_worlds, max_n), dtype=np.float64)
    latent_z = np.zeros((n_worlds, max_n), dtype=np.int8)

    pool_size = len(source_pool.source_ids)

    # Pre-draw fixed persistent histories per source ONLY when history_persistence_mode == "persistent_fixed"
    fixed_m_hist: np.ndarray | None = None
    fixed_k_hist: np.ndarray | None = None
    if config.history_persistence_mode == "persistent_fixed":
        hist_rng = _derive_rng(seed, f"persistent_history:{source_pool.pool_name}")
        fixed_m_hist = hist_rng.integers(config.history_min, config.history_max + 1, size=pool_size)
        fixed_k_hist = hist_rng.binomial(fixed_m_hist, source_pool.true_reliabilities)

    for w in range(n_worlds):
        y_w = int(y_true[w])
        if config.mode == "independent":
            n_rep = int(rng.integers(config.n_reports_min, config.n_reports_max + 1))
            chosen = rng.choice(pool_size, size=n_rep, replace=False)
            sids = source_pool.source_ids[chosen]
            hist_r = source_pool.true_reliabilities[chosen]
            # Optional deployment reliability shift: history reflects historical r, current world uses shifted r
            deploy_r = np.clip(hist_r + config.reliability_shift_delta, 0.01, 0.99)

            if fixed_m_hist is not None and fixed_k_hist is not None:
                m_hist = fixed_m_hist[chosen]
                k_hist = fixed_k_hist[chosen]
            else:
                m_hist = rng.integers(config.history_min, config.history_max + 1, size=n_rep)
                k_hist = rng.binomial(m_hist, hist_r)

            matches = rng.random(n_rep) < deploy_r
            s_w = np.where(matches, y_w, 1 - y_w).astype(np.int8)

            claims[w, :n_rep] = s_w
            mask[w, :n_rep] = True
            source_ids[w, :n_rep] = sids
            history_correct[w, :n_rep] = k_hist.astype(np.float32)
            history_total[w, :n_rep] = m_hist.astype(np.float32)
            cids = np.arange(n_rep, dtype=np.int64)
            observed_cluster_ids[w, :n_rep] = cids
            observed_copy_probs[w, :n_rep] = 1.0
            provenance_known[w, :n_rep] = True

            true_reliabilities[w, :n_rep] = deploy_r
            true_cluster_ids[w, :n_rep] = cids
            true_copy_probs[w, :n_rep] = 1.0
            latent_z[w, :n_rep] = s_w

        elif config.mode == "dependent":
            n_clusters = int(rng.integers(config.n_clusters_min, config.n_clusters_max + 1))
            if n_clusters > pool_size:
                raise ValueError(
                    f"n_clusters ({n_clusters}) exceeds pool size ({pool_size})."
                )
            origin_idx = rng.choice(pool_size, size=n_clusters, replace=False)
            cluster_sizes = rng.integers(
                config.cluster_size_min, config.cluster_size_max + 1, size=n_clusters
            )
            # Clip cluster sizes if total exceeds max_n
            while int(np.sum(cluster_sizes)) > max_n:
                largest = int(np.argmax(cluster_sizes))
                if cluster_sizes[largest] <= 1:
                    raise ValueError("max_reports_pad is smaller than n_clusters.")
                cluster_sizes[largest] -= 1

            pos = 0
            next_hidden_cid = n_clusters
            for j in range(n_clusters):
                sz = int(cluster_sizes[j])
                orig = int(origin_idx[j])
                orig_sid = int(source_pool.source_ids[orig])
                hist_q = float(source_pool.true_reliabilities[orig])
                deploy_q = float(np.clip(hist_q + config.reliability_shift_delta, 0.01, 0.99))

                if fixed_m_hist is not None and fixed_k_hist is not None:
                    m_j = int(fixed_m_hist[orig])
                    k_j = int(fixed_k_hist[orig])
                else:
                    m_j = int(rng.integers(config.history_min, config.history_max + 1))
                    k_j = int(rng.binomial(m_j, hist_q))

                # Latent cluster observation Z_j generated once from Y
                z_j = y_w if (rng.random() < deploy_q) else (1 - y_w)

                # Copy fidelity per report in cluster j
                if config.copy_prob_min == config.copy_prob_max:
                    c_vals = np.full(sz, config.copy_prob_min, dtype=np.float64)
                else:
                    c_vals = rng.uniform(config.copy_prob_min, config.copy_prob_max, size=sz)
                # Origin report (first in cluster) observes Z_j directly if exact, else noisy
                s_cluster = np.where(rng.random(sz) < c_vals, z_j, 1 - z_j).astype(np.int8)

                for ell in range(sz):
                    claims[w, pos] = s_cluster[ell]
                    mask[w, pos] = True
                    if config.independent_cluster_histories and ell > 0:
                        m_rep = int(rng.integers(config.history_min, config.history_max + 1))
                        k_rep = int(rng.binomial(m_rep, hist_q))
                    else:
                        m_rep, k_rep = m_j, k_j
                    source_ids[w, pos] = orig_sid
                    history_correct[w, pos] = float(k_rep)
                    history_total[w, pos] = float(m_rep)
                    true_reliabilities[w, pos] = deploy_q
                    true_cluster_ids[w, pos] = j
                    true_copy_probs[w, pos] = float(c_vals[ell])
                    latent_z[w, pos] = int(z_j)

                    is_obs_prov = False
                    if config.provenance_visibility == "observed":
                        is_obs_prov = True
                    elif config.provenance_visibility == "hidden":
                        is_obs_prov = False
                    elif config.provenance_visibility == "partial":
                        if config.provenance_masking_mode == "legacy_keep_origin":
                            is_obs_prov = (ell == 0) or (
                                rng.random() < config.partial_provenance_keep_prob
                            )
                        elif config.provenance_masking_mode == "mcar":
                            is_obs_prov = bool(rng.random() < config.partial_provenance_keep_prob)
                        elif config.provenance_masking_mode == "mnar_large_clusters":
                            # Informative missingness: larger copied clusters conceal provenance more often
                            keep_p = float(
                                np.clip(
                                    config.partial_provenance_keep_prob / max(1.0, 0.5 * sz),
                                    0.05,
                                    0.95,
                                )
                            )
                            is_obs_prov = bool(rng.random() < keep_p)
                        else:
                            raise ValueError(
                                f"Unknown provenance_masking_mode: {config.provenance_masking_mode}"
                            )

                    if is_obs_prov:
                        assigned_cid = j
                        if config.misattribute_provenance_prob > 0.0 and n_clusters > 1:
                            if rng.random() < config.misattribute_provenance_prob:
                                other_cids = [c for c in range(n_clusters) if c != j]
                                assigned_cid = int(rng.choice(other_cids))
                        observed_cluster_ids[w, pos] = assigned_cid
                        observed_copy_probs[w, pos] = float(c_vals[ell])
                        provenance_known[w, pos] = True
                    else:
                        if config.provenance_visibility == "hidden":
                            observed_cluster_ids[w, pos] = pos
                        else:
                            observed_cluster_ids[w, pos] = next_hidden_cid
                            next_hidden_cid += 1
                        observed_copy_probs[w, pos] = 1.0
                        provenance_known[w, pos] = False
                        if config.mask_hidden_provenance_source_ids:
                            source_ids[w, pos] = -1
                            # Also draw independent fresh history noise if not already independent,
                            # preventing exact (k_j, m_j) equality from leaking hidden clusters.
                            if not config.independent_cluster_histories and ell > 0:
                                m_h = int(rng.integers(config.history_min, config.history_max + 1))
                                k_h = int(rng.binomial(m_h, hist_q))
                                history_correct[w, pos] = float(k_h)
                                history_total[w, pos] = float(m_h)
                    pos += 1

            # Randomly permute active reports within world w so cluster order is not a positional shortcut!
            if pos > 1:
                perm = rng.permutation(pos)
                claims[w, :pos] = claims[w, perm]
                source_ids[w, :pos] = source_ids[w, perm]
                history_correct[w, :pos] = history_correct[w, perm]
                history_total[w, :pos] = history_total[w, perm]
                observed_cluster_ids[w, :pos] = observed_cluster_ids[w, perm]
                observed_copy_probs[w, :pos] = observed_copy_probs[w, perm]
                provenance_known[w, :pos] = provenance_known[w, perm]
                true_reliabilities[w, :pos] = true_reliabilities[w, perm]
                true_cluster_ids[w, :pos] = true_cluster_ids[w, perm]
                true_copy_probs[w, :pos] = true_copy_probs[w, perm]
                latent_z[w, :pos] = latent_z[w, perm]

            # Post-permutation anti-leakage relabeling (P0.2): reassign observed_cluster_ids on
            # unknown-provenance reports strictly in post-permutation order so generation order
            # cannot be recovered by sorting observed_cluster_ids. Preserves legacy hashes when
            # mask_hidden_provenance_source_ids is False.
            if config.mask_hidden_provenance_source_ids and pos > 0:
                pk_w = provenance_known[w, :pos]
                if not np.all(pk_w):
                    known_cids = observed_cluster_ids[w, :pos][pk_w]
                    next_cid = int(np.max(known_cids)) + 1 if known_cids.size > 0 else 0
                    for slot in range(pos):
                        if not pk_w[slot]:
                            observed_cluster_ids[w, slot] = next_cid
                            next_cid += 1
        else:
            raise ValueError(f"Unknown mode: {config.mode}")

    obs_prior = config.prior_pi if config.assumed_prior_pi is None else config.assumed_prior_pi
    observable = ObservableBatch(
        world_ids=world_ids,
        claims=claims,
        mask=mask,
        source_ids=source_ids,
        history_correct=history_correct,
        history_total=history_total,
        observed_cluster_ids=observed_cluster_ids,
        observed_copy_probs=observed_copy_probs,
        provenance_known=provenance_known,
        prior_pi=obs_prior,
        beta_alpha=config.beta_alpha,
        beta_beta=config.beta_beta,
    )
    privileged = PrivilegedBatch(
        world_ids=world_ids,
        y_true=y_true,
        true_reliabilities=true_reliabilities,
        true_cluster_ids=true_cluster_ids,
        true_copy_probs=true_copy_probs,
        latent_z=latent_z,
        true_prior_pi=config.prior_pi,
    )
    cfg_dict = config.to_dict()
    sha = compute_dataset_hash(observable, privileged, cfg_dict)
    manifest = DatasetManifest(
        dataset_name=config.dataset_name,
        split_name=split_name,
        generator_version=GENERATOR_VERSION,
        seed=seed,
        n_worlds=n_worlds,
        max_reports=max_n,
        world_id_range=(int(world_ids[0]), int(world_ids[-1])),
        source_pool_name=source_pool.pool_name,
        n_sources=len(source_pool.source_ids),
        config=cfg_dict,
        sha256=sha,
        locked=config.locked,
    )
    return WorldDataset(
        split_name=split_name,
        observable=observable,
        privileged=privileged,
        manifest=manifest,
    )


def generate_duplication_stress_suite(
    base_n_worlds: int,
    n_independent_clusters: int,
    copy_counts: tuple[int, ...] = (1, 2, 4, 8, 16),
    copy_prob: float = 1.0,
    seed: int = 2026,
    source_pool: SourcePool | None = None,
    beta_alpha: float = 2.0,
    beta_beta: float = 1.5,
    prior_pi: float = 0.5,
    history_min: int = 5,
    history_max: int = 25,
    permute_reports: bool = False,
    bloc_strength_mode: Literal["random", "weak_bloc", "strong_bloc"] = "random",
) -> dict[int, WorldDataset]:
    """Generate matched worlds E^(k) where cluster 0 is duplicated k times.

    All underlying latent worlds Y, independent observations Z_{0:C-1}, histories,
    and clusters 1..C-1 are held IDENTICAL across k in copy_counts, isolating pure
    duplication sensitivity D_k = |p(Y=1 | E^(k)) - p(Y=1 | E^(1))|.

    When `bloc_strength_mode` is `"weak_bloc"` (or `"strong_bloc"`), cluster 0's origin
    is ordered to be the lowest-reliability (or highest-reliability) among the C selected
    origins per world, directly testing Berti-Equille (2026) correlated-bloc regimes.
    """
    if source_pool is None:
        source_pool = create_source_pool(
            pool_name="duplication_stress_pool",
            n_sources=32,
            seed=seed,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta,
        )
    rng = _derive_rng(seed, "duplication_stress_base")
    pool_size = len(source_pool.source_ids)
    max_k = max(copy_counts)
    max_n = max_k + (n_independent_clusters - 1)

    # Pre-generate base latent worlds and independent cluster observations Z_0..Z_{C-1}
    y_true = (rng.random(base_n_worlds) < prior_pi).astype(np.int8)
    origin_indices = np.array(
        [rng.choice(pool_size, size=n_independent_clusters, replace=False) for _ in range(base_n_worlds)]
    )
    if bloc_strength_mode != "random" and n_independent_clusters > 1:
        for w in range(base_n_worlds):
            rels_w = source_pool.true_reliabilities[origin_indices[w]]
            # Rank by distance from 0.5 (informative strength) or raw reliability > 0.5
            # Use raw reliability in (0, 1) so weak_bloc has lowest r_0 and strong_bloc highest r_0
            order = np.argsort(rels_w)
            if bloc_strength_mode == "weak_bloc":
                origin_indices[w] = origin_indices[w, order]
            elif bloc_strength_mode == "strong_bloc":
                origin_indices[w] = origin_indices[w, order[::-1]]
            else:
                raise ValueError(f"Unknown bloc_strength_mode: {bloc_strength_mode}")

    m_hist = rng.integers(history_min, history_max + 1, size=(base_n_worlds, n_independent_clusters))
    q_true = source_pool.true_reliabilities[origin_indices]
    k_hist = rng.binomial(m_hist, q_true)
    z_latent = np.where(rng.random((base_n_worlds, n_independent_clusters)) < q_true, y_true[:, None], 1 - y_true[:, None]).astype(np.int8)

    # Pre-draw up to max_k copies for cluster 0 so E^(k1) is a strict prefix of E^(k2)
    dup_matches = rng.random((base_n_worlds, max_k)) < copy_prob
    dup_claims = np.where(dup_matches, z_latent[:, [0]], 1 - z_latent[:, [0]]).astype(np.int8)
    other_matches = rng.random((base_n_worlds, n_independent_clusters - 1)) < copy_prob
    other_claims = np.where(other_matches, z_latent[:, 1:], 1 - z_latent[:, 1:]).astype(np.int8)

    suite: dict[int, WorldDataset] = {}
    for k in copy_counts:
        n_rep = k + (n_independent_clusters - 1)
        claims = np.zeros((base_n_worlds, max_n), dtype=np.int8)
        mask = np.zeros((base_n_worlds, max_n), dtype=bool)
        source_ids = np.full((base_n_worlds, max_n), -1, dtype=np.int64)
        history_correct = np.zeros((base_n_worlds, max_n), dtype=np.float32)
        history_total = np.zeros((base_n_worlds, max_n), dtype=np.float32)
        obs_cids = np.full((base_n_worlds, max_n), -1, dtype=np.int64)
        obs_cprobs = np.ones((base_n_worlds, max_n), dtype=np.float32)
        prov_known = np.zeros((base_n_worlds, max_n), dtype=bool)
        true_r = np.full((base_n_worlds, max_n), 0.5, dtype=np.float64)
        true_cids = np.full((base_n_worlds, max_n), -1, dtype=np.int64)
        true_cprobs = np.ones((base_n_worlds, max_n), dtype=np.float64)
        lat_z = np.zeros((base_n_worlds, max_n), dtype=np.int8)

        # Populate k copies of cluster 0
        claims[:, :k] = dup_claims[:, :k]
        mask[:, :k] = True
        source_ids[:, :k] = source_pool.source_ids[origin_indices[:, [0]]]
        history_correct[:, :k] = k_hist[:, [0]].astype(np.float32)
        history_total[:, :k] = m_hist[:, [0]].astype(np.float32)
        obs_cids[:, :k] = 0
        obs_cprobs[:, :k] = float(copy_prob)
        prov_known[:, :k] = True
        true_r[:, :k] = q_true[:, [0]]
        true_cids[:, :k] = 0
        true_cprobs[:, :k] = float(copy_prob)
        lat_z[:, :k] = z_latent[:, [0]]

        # Populate remaining independent clusters 1..C-1
        if n_independent_clusters > 1:
            claims[:, k:n_rep] = other_claims
            mask[:, k:n_rep] = True
            source_ids[:, k:n_rep] = source_pool.source_ids[origin_indices[:, 1:]]
            history_correct[:, k:n_rep] = k_hist[:, 1:].astype(np.float32)
            history_total[:, k:n_rep] = m_hist[:, 1:].astype(np.float32)
            obs_cids[:, k:n_rep] = np.arange(1, n_independent_clusters, dtype=np.int64)[None, :]
            obs_cprobs[:, k:n_rep] = float(copy_prob)
            prov_known[:, k:n_rep] = True
            true_r[:, k:n_rep] = q_true[:, 1:]
            true_cids[:, k:n_rep] = np.arange(1, n_independent_clusters, dtype=np.int64)[None, :]
            true_cprobs[:, k:n_rep] = float(copy_prob)
            lat_z[:, k:n_rep] = z_latent[:, 1:]

        if permute_reports and n_rep > 1:
            perm_rng = _derive_rng(seed, f"dup_permute_k{k}")
            for w in range(base_n_worlds):
                p = perm_rng.permutation(n_rep)
                claims[w, :n_rep] = claims[w, p]
                source_ids[w, :n_rep] = source_ids[w, p]
                history_correct[w, :n_rep] = history_correct[w, p]
                history_total[w, :n_rep] = history_total[w, p]
                obs_cids[w, :n_rep] = obs_cids[w, p]
                obs_cprobs[w, :n_rep] = obs_cprobs[w, p]
                prov_known[w, :n_rep] = prov_known[w, p]
                true_r[w, :n_rep] = true_r[w, p]
                true_cids[w, :n_rep] = true_cids[w, p]
                true_cprobs[w, :n_rep] = true_cprobs[w, p]
                lat_z[w, :n_rep] = lat_z[w, p]

        world_ids = np.arange(base_n_worlds, dtype=np.int64)
        observable = ObservableBatch(
            world_ids=world_ids,
            claims=claims,
            mask=mask,
            source_ids=source_ids,
            history_correct=history_correct,
            history_total=history_total,
            observed_cluster_ids=obs_cids,
            observed_copy_probs=obs_cprobs,
            provenance_known=prov_known,
            prior_pi=prior_pi,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta,
        )
        privileged = PrivilegedBatch(
            world_ids=world_ids,
            y_true=y_true.copy(),
            true_reliabilities=true_r,
            true_cluster_ids=true_cids,
            true_copy_probs=true_cprobs,
            latent_z=lat_z,
            true_prior_pi=prior_pi,
        )
        cfg_dict: dict[str, object] = {
            "type": "duplication_stress",
            "k_copies": k,
            "copy_prob": copy_prob,
            "n_independent_clusters": n_independent_clusters,
            "base_n_worlds": base_n_worlds,
            "seed": seed,
        }
        if permute_reports:
            cfg_dict["permute_reports"] = True
        if bloc_strength_mode != "random":
            cfg_dict["bloc_strength_mode"] = bloc_strength_mode
        sha = compute_dataset_hash(observable, privileged, cfg_dict)
        manifest = DatasetManifest(
            dataset_name="duplication_stress",
            split_name=f"dup_k{k}",
            generator_version=GENERATOR_VERSION,
            seed=seed,
            n_worlds=base_n_worlds,
            max_reports=max_n,
            world_id_range=(0, base_n_worlds - 1),
            source_pool_name=source_pool.pool_name,
            n_sources=pool_size,
            config=cfg_dict,
            sha256=sha,
            locked=False,
        )
        suite[k] = WorldDataset(
            split_name=f"dup_k{k}",
            observable=observable,
            privileged=privileged,
            manifest=manifest,
        )
    return suite


def concat_world_datasets(
    datasets: list[WorldDataset],
    split_name: str,
    dataset_name: str | None = None,
) -> WorldDataset:
    """Concatenate multiple WorldDataset splits (e.g., mixed provenance visibility training)."""
    if not datasets:
        raise ValueError("Cannot concatenate empty dataset list.")
    max_n = max(ds.observable.max_reports for ds in datasets)

    def _pad_2d(arr: np.ndarray, fill_val: object) -> np.ndarray:
        if arr.shape[1] == max_n:
            return arr
        out = np.full((arr.shape[0], max_n), fill_val, dtype=arr.dtype)
        out[:, : arr.shape[1]] = arr
        return out

    obs_first = datasets[0].observable
    priv_first = datasets[0].privileged

    world_ids = np.arange(sum(ds.observable.n_worlds for ds in datasets), dtype=np.int64)
    observable = ObservableBatch(
        world_ids=world_ids,
        claims=np.concatenate([_pad_2d(ds.observable.claims, 0) for ds in datasets], axis=0),
        mask=np.concatenate([_pad_2d(ds.observable.mask, False) for ds in datasets], axis=0),
        source_ids=np.concatenate([_pad_2d(ds.observable.source_ids, -1) for ds in datasets], axis=0),
        history_correct=np.concatenate([_pad_2d(ds.observable.history_correct, 0.0) for ds in datasets], axis=0),
        history_total=np.concatenate([_pad_2d(ds.observable.history_total, 0.0) for ds in datasets], axis=0),
        observed_cluster_ids=np.concatenate([_pad_2d(ds.observable.observed_cluster_ids, -1) for ds in datasets], axis=0),
        observed_copy_probs=np.concatenate([_pad_2d(ds.observable.observed_copy_probs, 1.0) for ds in datasets], axis=0),
        provenance_known=np.concatenate([_pad_2d(ds.observable.provenance_known, False) for ds in datasets], axis=0),
        prior_pi=obs_first.prior_pi,
        beta_alpha=obs_first.beta_alpha,
        beta_beta=obs_first.beta_beta,
    )
    privileged = PrivilegedBatch(
        world_ids=world_ids,
        y_true=np.concatenate([ds.privileged.y_true for ds in datasets], axis=0),
        true_reliabilities=np.concatenate([_pad_2d(ds.privileged.true_reliabilities, 0.5) for ds in datasets], axis=0),
        true_cluster_ids=np.concatenate([_pad_2d(ds.privileged.true_cluster_ids, -1) for ds in datasets], axis=0),
        true_copy_probs=np.concatenate([_pad_2d(ds.privileged.true_copy_probs, 1.0) for ds in datasets], axis=0),
        latent_z=np.concatenate([_pad_2d(ds.privileged.latent_z, 0) for ds in datasets], axis=0),
        true_prior_pi=priv_first.true_prior_pi,
    )
    cfg_dict = {
        "type": "concat_world_datasets",
        "component_hashes": [ds.manifest.sha256 for ds in datasets],
        "component_splits": [ds.split_name for ds in datasets],
    }
    sha = compute_dataset_hash(observable, privileged, cfg_dict)
    manifest = DatasetManifest(
        dataset_name=dataset_name or datasets[0].manifest.dataset_name,
        split_name=split_name,
        generator_version=GENERATOR_VERSION,
        seed=datasets[0].manifest.seed,
        n_worlds=observable.n_worlds,
        max_reports=max_n,
        world_id_range=(0, observable.n_worlds - 1),
        source_pool_name=datasets[0].manifest.source_pool_name,
        n_sources=datasets[0].manifest.n_sources,
        config=cfg_dict,
        sha256=sha,
        locked=any(ds.manifest.locked for ds in datasets),
    )
    return WorldDataset(
        split_name=split_name,
        observable=observable,
        privileged=privileged,
        manifest=manifest,
    )

