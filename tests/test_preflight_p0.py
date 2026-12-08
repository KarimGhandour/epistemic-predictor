"""Phase P0 targeted confirmatory preflight regression tests (EPISTEMIC-CONFIRMATORY-003)."""

from __future__ import annotations

import numpy as np

from epistemic.evaluation.metrics import kl_divergence_bernoulli
from epistemic.oracle.latent_graph import exact_latent_provenance_batch
from epistemic.oracle.references import REFERENCE_TAXONOMY, o2_single_world_predict
from epistemic.predictors.classical import (
    ApproxPartitionBayesPredictor,
    ClassicalClusterBayesPredictor,
    HybridFallbackClusterPredictor,
    RobustShiftBayesPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch


def test_p01_id_dropout_100_no_untrained_embedding_influence() -> None:
    """At 100% source-ID dropout, no untrained embedding rows may exist or degrade seen-source predictions."""
    pool = create_source_pool("p01", n_sources=16, seed=101, beta_alpha=2.0, beta_beta=1.5)
    train_ds = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=600, mode="independent", n_reports_min=8, n_reports_max=8),
        split_name="train",
        seed=102,
        source_pool=pool,
    )
    dev_ds = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=250, mode="independent", n_reports_min=8, n_reports_max=8),
        split_name="dev",
        seed=103,
        source_pool=pool,
        world_id_offset=1000,
    )

    cfg_drop100 = NeuralTrainConfig(epochs=15, batch_size=64, seed=0, source_id_dropout=1.0, device="cpu")
    m_drop100 = TorchEpistemicPredictor("M1_id_dropout", cfg_drop100, name="M1_id_dropout_100").fit(
        train_ds.observable, train_ds.privileged.y_true
    )
    m_hist = TorchEpistemicPredictor(
        "M1_history_only", NeuralTrainConfig(epochs=15, batch_size=64, seed=0, device="cpu")
    ).fit(train_ds.observable, train_ds.privileged.y_true)

    assert m_drop100.source_to_idx == {}
    assert getattr(m_drop100.model, "emb", None) is None
    assert m_drop100.count_parameters() == m_hist.count_parameters()

    p_drop100 = m_drop100.predict_proba(dev_ds.observable)
    p_hist = m_hist.predict_proba(dev_ds.observable)
    # Identical architecture, seed, and disabled-ID contract => identical predictions
    assert float(np.max(np.abs(p_drop100 - p_hist))) < 1e-6


def test_p01_id_dropout_100_invariant_to_source_id_mutations() -> None:
    """Predictions must be bit-invariant to arbitrary source_id changes when identity is disabled."""
    pool = create_source_pool("p01b", n_sources=16, seed=201, beta_alpha=2.0, beta_beta=1.5)
    train_ds = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=200, mode="independent", n_reports_min=6, n_reports_max=6),
        split_name="train",
        seed=202,
        source_pool=pool,
    )
    eval_ds = generate_world_dataset(
        WorldGeneratorConfig(n_worlds=100, mode="independent", n_reports_min=6, n_reports_max=6),
        split_name="dev",
        seed=203,
        source_pool=pool,
        world_id_offset=500,
    )

    for arch in ("M1_id_dropout", "M1_flat_concat", "M1_id_history_gated"):
        model = TorchEpistemicPredictor(
            arch, NeuralTrainConfig(epochs=5, batch_size=64, seed=0, source_id_dropout=1.0, device="cpu")
        ).fit(train_ds.observable, train_ds.privileged.y_true)

        assert model.information_regime == "claims_and_history_identity_disabled"
        assert model.source_to_idx == {}

        p_orig = model.predict_proba(eval_ds.observable)
        mutated_sids = eval_ds.observable.source_ids.copy()
        mutated_sids[eval_ds.observable.mask] = 9999 - mutated_sids[eval_ds.observable.mask]
        obs_mut = ObservableBatch(
            world_ids=eval_ds.observable.world_ids,
            claims=eval_ds.observable.claims,
            mask=eval_ds.observable.mask,
            source_ids=mutated_sids,
            history_correct=eval_ds.observable.history_correct,
            history_total=eval_ds.observable.history_total,
            observed_cluster_ids=eval_ds.observable.observed_cluster_ids,
            observed_copy_probs=eval_ds.observable.observed_copy_probs,
            provenance_known=eval_ds.observable.provenance_known,
            prior_pi=eval_ds.observable.prior_pi,
            beta_alpha=eval_ds.observable.beta_alpha,
            beta_beta=eval_ds.observable.beta_beta,
        )
        p_mut = model.predict_proba(obs_mut)
        assert float(np.max(np.abs(p_orig - p_mut))) == 0.0


def test_p02_hidden_provenance_zero_metadata_order_padding_leakage() -> None:
    """Hidden provenance cannot be reconstructed from source_ids, observed_cluster_ids order, positions, or padding."""
    pool = create_source_pool("p02", n_sources=32, seed=301, beta_alpha=2.0, beta_beta=1.5)
    ds = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=400,
            mode="dependent",
            n_clusters_min=3,
            n_clusters_max=3,
            cluster_size_min=3,
            cluster_size_max=4,
            max_reports_pad=16,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="hidden_leak_audit",
        seed=302,
        source_pool=pool,
    )
    obs, priv = ds.observable, ds.privileged
    active = obs.mask
    padded = ~obs.mask

    # 1. Source IDs strictly masked to -1 on hidden reports
    assert np.all(obs.source_ids[active] == -1)
    assert np.all(~obs.provenance_known[active])

    # 2. Padding slots carry identically zero/default metadata independent of Y or clusters
    assert np.all(obs.claims[padded] == 0)
    assert np.all(obs.source_ids[padded] == -1)
    assert np.all(obs.history_correct[padded] == 0.0)
    assert np.all(obs.history_total[padded] == 0.0)
    assert np.all(obs.observed_cluster_ids[padded] == -1)

    # 3. Post-permutation observed_cluster_ids order must NOT leak true cluster adjacency
    same_cluster_cid_dist: list[float] = []
    diff_cluster_cid_dist: list[float] = []
    for w in range(obs.n_worlds):
        m = obs.mask[w]
        obs_cids = obs.observed_cluster_ids[w, m]
        true_cids = priv.true_cluster_ids[w, m]
        n = len(obs_cids)
        # Observed cluster IDs on hidden reports must be strictly post-permutation sequential 0..n-1
        assert np.array_equal(obs_cids, np.arange(n, dtype=np.int64))
        for i in range(n):
            for j in range(i + 1, n):
                d = float(abs(int(obs_cids[i]) - int(obs_cids[j])))
                if true_cids[i] == true_cids[j]:
                    same_cluster_cid_dist.append(d)
                else:
                    diff_cluster_cid_dist.append(d)
    # Under uniform random permutation, expected distance is identical for same-cluster vs diff-cluster pairs
    assert abs(float(np.mean(same_cluster_cid_dist)) - float(np.mean(diff_cluster_cid_dist))) < 0.15

    # 4. Reference taxonomy distinguishes O2_single_world vs O2_naive_unknown_singleton
    assert "O2_naive_unknown_singleton" in REFERENCE_TAXONOMY
    assert "B5_approx_partition_is" in REFERENCE_TAXONOMY


def test_p03_hybrid_fallback_neural_transparency() -> None:
    """HybridFallbackClusterPredictor must explicitly declare when it contains a neural component."""
    b5 = ClassicalClusterBayesPredictor()
    b6 = RobustShiftBayesPredictor(drift_prob=0.15)
    b5_is = ApproxPartitionBayesPredictor(n_samples=32)
    m1 = TorchEpistemicPredictor("M1_history_only", NeuralTrainConfig(epochs=2, device="cpu"))

    assert not b5.contains_neural_component
    assert not b6.contains_neural_component
    assert not b5_is.contains_neural_component
    assert m1.contains_neural_component

    hybrid_neural = HybridFallbackClusterPredictor(b5, m1, name="B5_M1_fallback_hybrid")
    hybrid_classical = HybridFallbackClusterPredictor(b5, b6, name="B5_B6_classical_fallback")
    assert hybrid_neural.contains_neural_component is True
    assert hybrid_classical.contains_neural_component is False


def test_p03_approx_partition_bayes_converges_to_exact_and_scales() -> None:
    """Classical ApproxPartitionBayesPredictor converges toward O4_latent_partition_exact and scales to n=20."""
    pool = create_source_pool("p03", n_sources=24, seed=401, beta_alpha=2.0, beta_beta=1.5)
    train_ds = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=500,
            mode="dependent",
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=1,
            cluster_size_max=3,
            copy_prob_min=0.90,
            copy_prob_max=0.90,
            max_reports_pad=10,
            provenance_visibility="observed",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="train",
        seed=402,
        source_pool=pool,
    )
    small_hidden = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=80,
            mode="dependent",
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=1,
            cluster_size_max=2,
            copy_prob_min=0.90,
            copy_prob_max=0.90,
            max_reports_pad=6,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="small_hidden",
        seed=403,
        source_pool=pool,
        world_id_offset=1000,
    )
    large_hidden = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=30,
            mode="dependent",
            n_clusters_min=4,
            n_clusters_max=4,
            cluster_size_min=4,
            cluster_size_max=5,
            copy_prob_min=0.90,
            copy_prob_max=0.90,
            max_reports_pad=20,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="large_hidden",
        seed=404,
        source_pool=pool,
        world_id_offset=2000,
    )

    p_exact, _ = exact_latent_provenance_batch(small_hidden.observable, copy_prob_prior=0.90, crp_theta=1.0)
    p_naive = o2_single_world_predict(small_hidden.observable, respect_provenance_known=True)

    b5_is_low = ApproxPartitionBayesPredictor(n_samples=8, crp_theta=1.0, fit_copy_prob=True, seed=0).fit(
        train_ds.observable, train_ds.privileged.y_true
    )
    b5_is_high = ApproxPartitionBayesPredictor(n_samples=128, crp_theta=1.0, fit_copy_prob=True, seed=0).fit(
        train_ds.observable, train_ds.privileged.y_true
    )
    p_low = b5_is_low.predict_proba(small_hidden.observable)
    p_high = b5_is_high.predict_proba(small_hidden.observable)

    kl_naive = kl_divergence_bernoulli(p_exact, p_naive)
    kl_low = kl_divergence_bernoulli(p_exact, p_low)
    kl_high = kl_divergence_bernoulli(p_exact, p_high)

    assert kl_high < 0.015
    assert kl_high < kl_low + 0.005
    assert kl_high < kl_naive * 0.25

    # Scales cleanly beyond Bell limit n=7 (here n=16..20)
    p_large = b5_is_high.predict_proba(large_hidden.observable)
    assert p_large.shape == (30,)
    assert np.all(np.isfinite(p_large))
    assert np.all((p_large >= 0.0) & (p_large <= 1.0))
    assert int(b5_is_high.last_partitions_evaluated[0]) == 128
