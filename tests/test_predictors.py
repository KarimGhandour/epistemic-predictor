"""Unit tests for classical and neural predictors: invariances, boundaries, and smoke fits."""

from __future__ import annotations

import numpy as np

from epistemic.predictors.classical import (
    DawidSkenePredictor,
    EmpiricalBayesIndependentPredictor,
    MajorityVotePredictor,
    SmoothedVoteFrequencyPredictor,
)
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    generate_duplication_stress_suite,
    generate_world_dataset,
)
from epistemic.worlds.schemas import ObservableBatch


def _permute_reports(obs: ObservableBatch, seed: int = 99) -> ObservableBatch:
    rng = np.random.default_rng(seed)
    w_count, max_n = obs.claims.shape
    claims = obs.claims.copy()
    mask = obs.mask.copy()
    sids = obs.source_ids.copy()
    hc = obs.history_correct.copy()
    ht = obs.history_total.copy()
    oc = obs.observed_cluster_ids.copy()
    ocp = obs.observed_copy_probs.copy()
    pk = obs.provenance_known.copy()
    for w in range(w_count):
        perm = rng.permutation(max_n)
        claims[w] = claims[w, perm]
        mask[w] = mask[w, perm]
        sids[w] = sids[w, perm]
        hc[w] = hc[w, perm]
        ht[w] = ht[w, perm]
        oc[w] = oc[w, perm]
        ocp[w] = ocp[w, perm]
        pk[w] = pk[w, perm]
    return ObservableBatch(
        world_ids=obs.world_ids,
        claims=claims,
        mask=mask,
        source_ids=sids,
        history_correct=hc,
        history_total=ht,
        observed_cluster_ids=oc,
        observed_copy_probs=ocp,
        provenance_known=pk,
        prior_pi=obs.prior_pi,
        beta_alpha=obs.beta_alpha,
        beta_beta=obs.beta_beta,
    )


def test_classical_baselines_validity_and_permutation_invariance() -> None:
    cfg = WorldGeneratorConfig(dataset_name="pred_test", mode="independent", n_worlds=300, n_reports_min=6, n_reports_max=6)
    train_ds = generate_world_dataset(cfg, "train", seed=1)
    dev_ds = generate_world_dataset(cfg, "dev", seed=2)
    dev_perm = _permute_reports(dev_ds.observable)

    for model in (
        MajorityVotePredictor(),
        SmoothedVoteFrequencyPredictor(),
        DawidSkenePredictor(max_iter=30),
        EmpiricalBayesIndependentPredictor(),
    ):
        model.fit(train_ds.observable, train_ds.privileged.y_true)
        p1 = model.predict_proba(dev_ds.observable)
        p2 = model.predict_proba(dev_perm)
        assert p1.shape == (300,)
        assert np.all((p1 >= 0.0) & (p1 <= 1.0))
        assert np.allclose(p1, p2, atol=1e-10), f"{model.name} is not permutation invariant!"


def test_neural_permutation_invariance_and_flat_non_invariance() -> None:
    cfg = WorldGeneratorConfig(dataset_name="neural_test", mode="independent", n_worlds=200, n_reports_min=6, n_reports_max=6)
    train_ds = generate_world_dataset(cfg, "train", seed=10)
    dev_ds = generate_world_dataset(cfg, "dev", seed=11)
    dev_perm = _permute_reports(dev_ds.observable)

    tcfg = NeuralTrainConfig(epochs=3, batch_size=64, seed=0, device="cpu", hidden_dim=32)

    for arch in ("B1_raw_neural", "B2_source_id_neural", "M1_deepsets", "M1_history_only"):
        model = TorchEpistemicPredictor(arch=arch, train_config=tcfg).fit(
            train_ds.observable, train_ds.privileged.y_true
        )
        p1 = model.predict_proba(dev_ds.observable)
        p2 = model.predict_proba(dev_perm)
        assert np.all((p1 >= 0.0) & (p1 <= 1.0))
        assert np.allclose(p1, p2, atol=1e-5), f"{arch} violated permutation invariance!"

    # Flat concat ablation intentionally lacks permutation invariance (representation difference)
    flat = TorchEpistemicPredictor(arch="M1_flat_concat", train_config=tcfg).fit(
        train_ds.observable, train_ds.privileged.y_true
    )
    pf1 = flat.predict_proba(dev_ds.observable)
    pf2 = flat.predict_proba(dev_perm)
    assert not np.allclose(pf1, pf2, atol=1e-4)


def test_m2_cluster_aware_exact_copy_invariance() -> None:
    cfg = WorldGeneratorConfig(
        dataset_name="dep_pred_test",
        mode="dependent",
        n_worlds=200,
        n_clusters_min=2,
        n_clusters_max=3,
        cluster_size_min=1,
        cluster_size_max=4,
        copy_prob_min=0.85,
        copy_prob_max=1.0,
    )
    train_ds = generate_world_dataset(cfg, "train", seed=3)
    tcfg = NeuralTrainConfig(epochs=3, batch_size=64, seed=0, device="cpu", hidden_dim=32)
    m2 = TorchEpistemicPredictor(arch="M2_cluster_aware", train_config=tcfg).fit(
        train_ds.observable, train_ds.privileged.y_true
    )

    suite = generate_duplication_stress_suite(
        base_n_worlds=40, n_independent_clusters=3, copy_counts=(1, 4, 16), copy_prob=1.0, seed=5
    )
    p1 = m2.predict_proba(suite[1].observable)
    p4 = m2.predict_proba(suite[4].observable)
    p16 = m2.predict_proba(suite[16].observable)
    # By construction (within-cluster mean + zero std + zero noisy_eff_k at c=1.0), exact copies are invariant!
    assert np.allclose(p1, p4, atol=1e-5)
    assert np.allclose(p1, p16, atol=1e-5)
