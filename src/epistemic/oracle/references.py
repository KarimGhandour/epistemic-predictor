"""Repaired Bayesian reference hierarchy (O1, O2, O3, O4) and double-counting audits.

Explicitly distinguishes:
- O1_privileged: exact oracle conditioning on true simulator parameters.
- O2_single_world: exact observable oracle conditioning strictly on current world
  reports, current-world verified histories, observed provenance, and population prior.
- O3_cross_world: exact training-conditioned oracle pooling legitimate persistent-source
  evidence across labeled training worlds plus disjoint current-world histories, with
  explicit double-counting safeguards.
- O4_*: information-restricted oracle family matched to specific observable subsets
  (claims only, claims + source_id, claims + history, observed provenance, partial provenance).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import betaln, logsumexp

from epistemic.oracle.exact import (
    _normalize_binary_log_joint,
    _safe_log_prob,
    exact_posterior_beta_marginalized_single,
    exact_posterior_dependent_single,
    exact_posterior_independent_batch,
    privileged_oracle_predict,
)
from epistemic.worlds.schemas import ObservableBatch, PrivilegedBatch

REFERENCE_TAXONOMY: dict[str, dict[str, str]] = {
    "O1_privileged": {
        "category": "privileged_true_parameter_reference",
        "exact_under_model": "yes_privileged_upper_bound",
        "notes": "Conditions on simulator true r_i/q_j, true cluster assignments, and true copy probs.",
    },
    "O2_single_world": {
        "category": "exact_observable_posterior_when_provenance_observed",
        "exact_under_model": "yes_when_100pct_provenance_known_or_independent",
        "notes": (
            "Exact single-world Bayes posterior ONLY when provenance is 100% observed (or worlds "
            "are independent). Under partial or hidden provenance, treating unknown reports as "
            "isolated singletons is a MISSPECIFIED naive-singleton reference (O2_naive_unknown_singleton), "
            "NOT the exact provenance-marginalized Bayes posterior."
        ),
    },
    "O2_naive_unknown_singleton": {
        "category": "misspecified_naive_singleton_reference",
        "exact_under_model": "no_ignores_latent_copying_among_unknown_reports",
        "notes": (
            "Alias for o2_single_world_predict under partial/hidden provenance; explicitly NOT "
            "an exact information-matched reference because exact inference must marginalize "
            "over latent dependency partitions."
        ),
    },
    "O3_cross_world": {
        "category": "exact_cross_world_training_conditioned_posterior",
        "exact_under_model": "yes_stationary_persistent_sources",
        "notes": "Pools labeled training claims across persistent source IDs plus disjoint eval histories.",
    },
    "O4_latent_partition_exact": {
        "category": "exact_latent_partition_marginalization",
        "exact_under_model": "yes_under_crp_partition_prior_for_n_le_7",
        "notes": "Exhaustively sums over all constraint-consistent set partitions (Bell number B_n).",
    },
    "B5_approx_partition_is": {
        "category": "classical_approximate_bayesian_marginalization",
        "exact_under_model": "asymptotically_exact_crp_importance_sampling",
        "notes": "Purely classical Monte Carlo marginalization over constrained CRP partitions; scales to arbitrary n.",
    },
    "O2_stationary_under_drift": {
        "category": "misspecified_stationary_bayesian_under_reliability_drift",
        "exact_under_model": "no_assumes_r_deploy_equals_r_hist",
        "notes": "Stationary O2/B3_EB predictor evaluated under silent deployment reliability shift.",
    },
}


def o1_privileged_predict(
    observable: ObservableBatch,
    privileged: PrivilegedBatch,
) -> np.ndarray:
    """O1: Privileged oracle using true simulator reliabilities, clusters, and prior."""
    return privileged_oracle_predict(observable, privileged)


def o2_single_world_predict(
    observable: ObservableBatch,
    assume_independent: bool = False,
    respect_provenance_known: bool = True,
) -> np.ndarray:
    """O2: Single-world observable reference strictly avoiding hidden-cluster leakage.

    When provenance is 100% observed (or worlds are independent), this is the EXACT
    observable-information Bayesian posterior under the generative model.
    When provenance is partial or hidden (`provenance_known` contains False entries),
    treating unknown reports as isolated singletons is a MISSPECIFIED naive-singleton
    reference (`O2_naive_unknown_singleton`) rather than exact latent-partition Bayes;
    use `exact_latent_provenance_batch` (n <= 7) or `ApproxPartitionBayesPredictor`
    for provenance-marginalized inference.
    """
    alphas = observable.beta_alpha + observable.history_correct.astype(np.float64)
    betas = observable.beta_beta + (
        observable.history_total.astype(np.float64)
        - observable.history_correct.astype(np.float64)
    )
    q_bar = np.where(observable.mask, alphas / (alphas + betas), 0.5)

    if assume_independent:
        return exact_posterior_independent_batch(
            claims=observable.claims,
            reliabilities=q_bar,
            mask=observable.mask,
            prior_pi=observable.prior_pi,
        )

    w_count = observable.n_worlds
    out = np.empty(w_count, dtype=np.float64)
    for w in range(w_count):
        m = observable.mask[w]
        cids = observable.observed_cluster_ids[w, m].copy()
        pk = observable.provenance_known[w, m]
        cprobs = observable.observed_copy_probs[w, m].astype(np.float64).copy()

        if respect_provenance_known:
            # Force unknown-provenance reports into isolated singleton clusters with copy_prob=1.0
            next_cid = int(np.max(cids)) + 1 if cids.size > 0 else 0
            for idx in range(len(cids)):
                if not pk[idx]:
                    cids[idx] = next_cid
                    next_cid += 1
                    cprobs[idx] = 1.0

        # Singleton check
        if cids.size == np.unique(cids).size and np.allclose(cprobs, 1.0):
            # Only group by source_id if provenance_known is True (legitimate independent repeated claims)
            sids = observable.source_ids[w, m].copy()
            if respect_provenance_known:
                sids = np.where(pk, sids, -1)
            out[w] = exact_posterior_beta_marginalized_single(
                claims=observable.claims[w, m],
                source_ids=sids,
                alphas=alphas[w, m],
                betas=betas[w, m],
                prior_pi=observable.prior_pi,
            )
        else:
            cluster_q = q_bar[w, m].copy()
            for cid in np.unique(cids):
                idx = np.where(cids == cid)[0]
                cluster_q[idx] = float(np.mean(cluster_q[idx]))
            out[w] = exact_posterior_dependent_single(
                claims=observable.claims[w, m],
                cluster_ids=cids,
                cluster_reliabilities=cluster_q,
                copy_probs=cprobs,
                prior_pi=observable.prior_pi,
            )
    return out


def audit_history_double_counting(
    train_obs: ObservableBatch,
    eval_obs: ObservableBatch | None = None,
) -> dict[str, Any]:
    """Audit whether per-source histories (k, m) are fixed across worlds or freshly drawn.

    If a source carries an identical fixed track record (k_s, m_s) across multiple worlds,
    summing (k_s, m_s) across training worlds or adding it again at evaluation time
    constitutes statistical double counting.
    """
    active = train_obs.mask & (train_obs.source_ids >= 0)
    sids = train_obs.source_ids[active]
    k_vals = train_obs.history_correct[active]
    m_vals = train_obs.history_total[active]
    unique_sids = np.unique(sids)

    n_multi_occ = 0
    n_constant_hist = 0
    for s in unique_sids:
        sel = sids == s
        if int(np.sum(sel)) < 2:
            continue
        n_multi_occ += 1
        ks = k_vals[sel]
        ms = m_vals[sel]
        if np.all(ks == ks[0]) and np.all(ms == ms[0]):
            n_constant_hist += 1

    if n_multi_occ == 0:
        regime = "insufficient_repeats"
        safe_to_sum_train_histories = False
    elif n_constant_hist == n_multi_occ:
        regime = "persistent_fixed_history"
        safe_to_sum_train_histories = False
    elif n_constant_hist == 0:
        regime = "per_world_fresh_history"
        safe_to_sum_train_histories = True
    else:
        regime = "mixed_history_pattern"
        safe_to_sum_train_histories = False

    shared_with_eval = 0
    if eval_obs is not None:
        eval_sids = np.unique(eval_obs.source_ids[eval_obs.mask & (eval_obs.source_ids >= 0)])
        shared_with_eval = int(len(np.intersect1d(unique_sids, eval_sids)))

    return {
        "regime": regime,
        "n_unique_train_sources": int(len(unique_sids)),
        "n_sources_with_multiple_train_worlds": int(n_multi_occ),
        "n_sources_with_constant_history": int(n_constant_hist),
        "n_shared_sources_with_eval": shared_with_eval,
        "safe_to_sum_train_histories": safe_to_sum_train_histories,
    }


def _collect_train_independent_counts(
    train_obs: ObservableBatch,
    train_y: np.ndarray,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Collect per-source labeled claim counts (a_s, b_s) and summed train histories (K_s, M_s)."""
    y = np.asarray(train_y, dtype=np.int8)
    claim_counts: dict[int, list[float]] = {}
    hist_counts: dict[int, list[float]] = {}

    for w in range(train_obs.n_worlds):
        m = train_obs.mask[w]
        y_w = int(y[w])
        sids = train_obs.source_ids[w, m]
        claims = train_obs.claims[w, m]
        ks = train_obs.history_correct[w, m]
        ms = train_obs.history_total[w, m]
        for sid, c_val, k_val, m_val in zip(sids, claims, ks, ms, strict=True):
            s_int = int(sid)
            if s_int < 0:
                continue
            if s_int not in claim_counts:
                claim_counts[s_int] = [0.0, 0.0]
                hist_counts[s_int] = [0.0, 0.0]
            if int(c_val) == y_w:
                claim_counts[s_int][0] += 1.0
            else:
                claim_counts[s_int][1] += 1.0
            hist_counts[s_int][0] += float(k_val)
            hist_counts[s_int][1] += float(m_val)

    return (
        {s: (v[0], v[1]) for s, v in claim_counts.items()},
        {s: (v[0], v[1]) for s, v in hist_counts.items()},
    )


def o3_cross_world_independent_predict(
    train_obs: ObservableBatch,
    train_y: np.ndarray,
    eval_obs: ObservableBatch,
    history_conditioning: Literal[
        "train_labels_only",
        "train_labels_plus_eval_hist",
        "train_labels_and_fresh_train_hist_plus_eval_hist",
    ] = "train_labels_plus_eval_hist",
) -> np.ndarray:
    """O3: Exact cross-world training-conditioned Bayesian oracle for independent worlds.

    Computes r_s | D_train, h_s ~ Beta(alpha_0 + a_s + k_eff, beta_0 + b_s + (m_eff - k_eff))
    and marginalizes r_s exactly via Beta-Binomial conjugacy at evaluation time.

    Modes:
    - `train_labels_only`: Exact O4_claims_and_id reference (ignores all histories; optimal for B2).
    - `train_labels_plus_eval_hist`: Pools labeled training claims (a_s, b_s) + current eval
      history (k_eval, m_eval), assuming eval history is disjoint from training worlds.
    - `train_labels_and_fresh_train_hist_plus_eval_hist`: Also pools training histories;
      enforces double-counting audit and raises ValueError if train histories are fixed/repeated.
    """
    if history_conditioning == "train_labels_and_fresh_train_hist_plus_eval_hist":
        audit = audit_history_double_counting(train_obs, eval_obs)
        if not audit["safe_to_sum_train_histories"]:
            raise ValueError(
                "Double-counting guard triggered: training histories are not verified per-world fresh "
                f"(regime={audit['regime']}). Use `train_labels_plus_eval_hist` instead."
            )

    claim_counts, train_hist_counts = _collect_train_independent_counts(train_obs, train_y)
    alpha0 = float(eval_obs.beta_alpha)
    beta0 = float(eval_obs.beta_beta)

    out = np.empty(eval_obs.n_worlds, dtype=np.float64)
    for w in range(eval_obs.n_worlds):
        m = eval_obs.mask[w]
        claims = eval_obs.claims[w, m]
        sids = eval_obs.source_ids[w, m]
        ks = eval_obs.history_correct[w, m].astype(np.float64)
        ms = eval_obs.history_total[w, m].astype(np.float64)

        alphas = np.empty(len(claims), dtype=np.float64)
        betas = np.empty(len(claims), dtype=np.float64)
        for i in range(len(claims)):
            sid = int(sids[i])
            a_s, b_s = claim_counts.get(sid, (0.0, 0.0)) if sid >= 0 else (0.0, 0.0)
            if history_conditioning == "train_labels_only":
                k_eff, m_eff = 0.0, 0.0
            elif history_conditioning == "train_labels_plus_eval_hist":
                k_eff, m_eff = float(ks[i]), float(ms[i])
            else:
                kt, mt = train_hist_counts.get(sid, (0.0, 0.0)) if sid >= 0 else (0.0, 0.0)
                k_eff = kt + float(ks[i])
                m_eff = mt + float(ms[i])
            alphas[i] = alpha0 + a_s + k_eff
            betas[i] = beta0 + b_s + (m_eff - k_eff)

        out[w] = exact_posterior_beta_marginalized_single(
            claims=claims,
            source_ids=sids,
            alphas=alphas,
            betas=betas,
            prior_pi=eval_obs.prior_pi,
        )
    return out


def o3_cross_world_dependent_predict(
    train_obs: ObservableBatch,
    train_y: np.ndarray,
    eval_obs: ObservableBatch,
    n_quad_points: int = 81,
) -> np.ndarray:
    """O3 for dependent worlds: exact 1D quadrature posterior over origin reliability q_s.

    Correctly avoids double-counting copied reports within a training cluster: each
    training cluster j with origin source s contributes ONE marginalized factor
    P(S_{w,j} | Y_w, q_s, c_{w,j}) to the likelihood of q_s (NOT k_j separate draws).
    """
    y = np.asarray(train_y, dtype=np.int8)
    alpha0 = float(eval_obs.beta_alpha)
    beta0 = float(eval_obs.beta_beta)

    # Gauss-Legendre nodes/weights on (0, 1)
    nodes_m11, weights_m11 = leggauss(n_quad_points)
    q_grid = 0.5 * (nodes_m11 + 1.0)
    w_grid = 0.5 * weights_m11
    log_w = np.log(w_grid)
    log_q = np.log(q_grid)
    log_1mq = np.log(1.0 - q_grid)

    # Accumulate exact per-origin cluster log-likelihoods over q_grid from labeled training worlds
    source_ll_grid: dict[int, np.ndarray] = {}
    for w in range(train_obs.n_worlds):
        m = train_obs.mask[w]
        y_w = int(y[w])
        cids = train_obs.observed_cluster_ids[w, m]
        sids = train_obs.source_ids[w, m]
        claims = train_obs.claims[w, m]
        cprobs = train_obs.observed_copy_probs[w, m].astype(np.float64)
        pk = train_obs.provenance_known[w, m]

        for cid in np.unique(cids):
            idx = np.where(cids == cid)[0]
            if not np.all(pk[idx]):
                continue
            orig_sid = int(sids[idx[0]])
            if orig_sid < 0:
                continue
            s_j = claims[idx]
            c_j = cprobs[idx]
            ll_s_z1 = float(np.sum(_safe_log_prob(np.where(s_j == 1, c_j, 1.0 - c_j))))
            ll_s_z0 = float(np.sum(_safe_log_prob(np.where(s_j == 0, c_j, 1.0 - c_j))))

            # P(S_j | Y=y_w, q) = q*P(S_j|Z=y_w) + (1-q)*P(S_j|Z=1-y_w)
            ll_match = ll_s_z1 if y_w == 1 else ll_s_z0
            ll_miss = ll_s_z0 if y_w == 1 else ll_s_z1
            term_match = log_q + ll_match
            term_miss = log_1mq + ll_miss
            cluster_ll = logsumexp(np.stack([term_match, term_miss], axis=0), axis=0)
            if orig_sid not in source_ll_grid:
                source_ll_grid[orig_sid] = np.zeros_like(q_grid)
            source_ll_grid[orig_sid] += cluster_ll

    # Evaluate each test world: exact posterior mean q_bar_j given train clusters + eval history
    out = np.empty(eval_obs.n_worlds, dtype=np.float64)
    for w in range(eval_obs.n_worlds):
        m = eval_obs.mask[w]
        cids = eval_obs.observed_cluster_ids[w, m].copy()
        sids = eval_obs.source_ids[w, m]
        claims = eval_obs.claims[w, m]
        ks = eval_obs.history_correct[w, m].astype(np.float64)
        ms = eval_obs.history_total[w, m].astype(np.float64)
        cprobs = eval_obs.observed_copy_probs[w, m].astype(np.float64).copy()
        pk = eval_obs.provenance_known[w, m]

        next_cid = int(np.max(cids)) + 1 if cids.size > 0 else 0
        for i in range(len(cids)):
            if not pk[i]:
                cids[i] = next_cid
                next_cid += 1
                cprobs[i] = 1.0

        cluster_q = np.empty(len(claims), dtype=np.float64)
        for cid in np.unique(cids):
            idx = np.where(cids == cid)[0]
            k_j = float(np.mean(ks[idx]))
            m_j = float(np.mean(ms[idx]))
            a_post = alpha0 + k_j
            b_post = beta0 + (m_j - k_j)
            orig_sid = int(sids[idx[0]]) if np.all(pk[idx]) else -1
            if orig_sid in source_ll_grid:
                log_prior = (
                    (a_post - 1.0) * log_q + (b_post - 1.0) * log_1mq - betaln(a_post, b_post)
                )
                log_unnorm = log_prior + source_ll_grid[orig_sid] + log_w
                log_norm = float(logsumexp(log_unnorm))
                q_bar = float(np.sum(np.exp(log_unnorm - log_norm) * q_grid))
            else:
                q_bar = a_post / (a_post + b_post)
            cluster_q[idx] = float(np.clip(q_bar, 1e-12, 1.0 - 1e-12))

        out[w] = exact_posterior_dependent_single(
            claims=claims,
            cluster_ids=cids,
            cluster_reliabilities=cluster_q,
            copy_probs=cprobs,
            prior_pi=eval_obs.prior_pi,
        )
    return out


def o4_claims_only_predict(
    eval_obs: ObservableBatch,
    train_obs: ObservableBatch | None = None,
    train_y: np.ndarray | None = None,
) -> np.ndarray:
    """O4_claims_only: Exact posterior using ONLY raw claims S_{1:n}.

    If `train_obs` and `train_y` are omitted, marginalizes r_i ~ Beta(alpha_0, beta_0)
    to r_bar_0 = alpha_0 / (alpha_0 + beta_0). If provided, conditions on the finite
    training pool's empirical mean claim accuracy r_hat (exact Bayes optimal for
    raw-claims-only models trained on a fixed finite pool such as B1_raw_neural).
    """
    if train_obs is not None and train_y is not None:
        y = np.asarray(train_y, dtype=np.int8)[:, None]
        correct = np.sum((train_obs.claims == y) & train_obs.mask)
        total = np.sum(train_obs.mask)
        r_eff = float(
            (eval_obs.beta_alpha + correct)
            / (eval_obs.beta_alpha + eval_obs.beta_beta + total)
        )
        pi_eff = float(np.mean(train_y))
    else:
        r_eff = float(eval_obs.beta_alpha / (eval_obs.beta_alpha + eval_obs.beta_beta))
        pi_eff = float(eval_obs.prior_pi)

    rels = np.full(eval_obs.claims.shape, r_eff, dtype=np.float64)
    return exact_posterior_independent_batch(
        claims=eval_obs.claims,
        reliabilities=rels,
        mask=eval_obs.mask,
        prior_pi=pi_eff,
    )


def o4_claims_and_id_predict(
    train_obs: ObservableBatch,
    train_y: np.ndarray,
    eval_obs: ObservableBatch,
) -> np.ndarray:
    """O4_claims_and_id: Exact Bayes-optimal reference for B2 (claims + source_id, NO history)."""
    return o3_cross_world_independent_predict(
        train_obs=train_obs,
        train_y=train_y,
        eval_obs=eval_obs,
        history_conditioning="train_labels_only",
    )


def o4_claims_and_history_predict(eval_obs: ObservableBatch) -> np.ndarray:
    """O4_claims_and_history: Exact Bayes-optimal reference for M1_history_only & B3_EB."""
    return o2_single_world_predict(
        eval_obs, assume_independent=True, respect_provenance_known=True
    )


__all__ = [
    "REFERENCE_TAXONOMY",
    "audit_history_double_counting",
    "o1_privileged_predict",
    "o2_single_world_predict",
    "o3_cross_world_dependent_predict",
    "o3_cross_world_independent_predict",
    "o4_claims_and_history_predict",
    "o4_claims_and_id_predict",
    "o4_claims_only_predict",
    "_normalize_binary_log_joint",
]
