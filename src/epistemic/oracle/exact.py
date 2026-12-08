"""Numerically stable log-space exact Bayesian oracles for independent and dependent worlds."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.special import betaln, logsumexp

from epistemic.worlds.schemas import ObservableBatch, PrivilegedBatch


def _safe_log_prob(p: np.ndarray) -> np.ndarray:
    """Compute log(p) mapping 0.0 cleanly to -inf without runtime warnings."""
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.full_like(p_arr, -np.inf, dtype=np.float64)
    pos = p_arr > 0.0
    out[pos] = np.log(p_arr[pos])
    return out


def _normalize_binary_log_joint(log_p0: np.ndarray, log_p1: np.ndarray) -> np.ndarray:
    """Return P(Y=1 | evidence) from unnormalized binary log-joints, checking contradictions."""
    l0 = np.asarray(log_p0, dtype=np.float64)
    l1 = np.asarray(log_p1, dtype=np.float64)
    both_neg_inf = np.isneginf(l0) & np.isneginf(l1)
    if np.any(both_neg_inf):
        raise ValueError(
            "Zero-probability evidence contradiction: both Y=0 and Y=1 have -inf log-likelihood."
        )
    out = np.empty_like(l1, dtype=np.float64)
    only_1 = np.isneginf(l0) & ~np.isneginf(l1)
    only_0 = np.isneginf(l1) & ~np.isneginf(l0)
    both_finite = ~only_1 & ~only_0
    out[only_1] = 1.0
    out[only_0] = 0.0
    if np.any(both_finite):
        stacked = np.stack([l0[both_finite], l1[both_finite]], axis=-1)
        lse = logsumexp(stacked, axis=-1)
        out[both_finite] = np.exp(l1[both_finite] - lse)
    return out


def exact_posterior_independent_single(
    claims: np.ndarray,
    reliabilities: np.ndarray,
    prior_pi: float = 0.5,
) -> float:
    """Exact log-space P(Y=1 | S_{1:n}, r_{1:n}) for conditionally independent sources."""
    if not (0.0 <= prior_pi <= 1.0):
        raise ValueError(f"prior_pi must lie in [0, 1], got {prior_pi}")
    s = np.asarray(claims, dtype=np.int8)
    r = np.asarray(reliabilities, dtype=np.float64)
    if s.shape != r.shape:
        raise ValueError(f"Shape mismatch: claims {s.shape} vs reliabilities {r.shape}")
    if np.any((r < 0.0) | (r > 1.0)):
        raise ValueError("Reliabilities must lie in [0, 1].")
    if s.size == 0:
        return float(prior_pi)

    p_given_1 = np.where(s == 1, r, 1.0 - r)
    p_given_0 = np.where(s == 0, r, 1.0 - r)

    log_p1 = float(_safe_log_prob(np.array(prior_pi))) + float(np.sum(_safe_log_prob(p_given_1)))
    log_p0 = float(_safe_log_prob(np.array(1.0 - prior_pi))) + float(
        np.sum(_safe_log_prob(p_given_0))
    )
    return float(_normalize_binary_log_joint(np.array([log_p0]), np.array([log_p1]))[0])


def exact_posterior_independent_batch(
    claims: np.ndarray,
    reliabilities: np.ndarray,
    mask: np.ndarray,
    prior_pi: float = 0.5,
) -> np.ndarray:
    """Vectorized exact log-space P(Y=1 | S, r) across a batch of independent worlds."""
    if not (0.0 <= prior_pi <= 1.0):
        raise ValueError(f"prior_pi must lie in [0, 1], got {prior_pi}")
    s = np.asarray(claims, dtype=np.int8)
    r = np.asarray(reliabilities, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if np.any((r[m] < 0.0) | (r[m] > 1.0)):
        raise ValueError("All active reliabilities must lie in [0, 1].")

    p_given_1 = np.where(s == 1, r, 1.0 - r)
    p_given_0 = np.where(s == 0, r, 1.0 - r)

    # Masked positions contribute 0.0 in log space (likelihood factor 1.0).
    lp1_terms = np.where(m, _safe_log_prob(np.where(m, p_given_1, 1.0)), 0.0)
    lp0_terms = np.where(m, _safe_log_prob(np.where(m, p_given_0, 1.0)), 0.0)

    prior_lp1 = float(_safe_log_prob(np.array(prior_pi)))
    prior_lp0 = float(_safe_log_prob(np.array(1.0 - prior_pi)))

    log_p1 = prior_lp1 + np.sum(lp1_terms, axis=1)
    log_p0 = prior_lp0 + np.sum(lp0_terms, axis=1)
    return _normalize_binary_log_joint(log_p0, log_p1)


def exact_posterior_beta_marginalized_single(
    claims: np.ndarray,
    source_ids: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    prior_pi: float = 0.5,
) -> float:
    """Exact Beta-Binomial marginalized posterior P(Y=1 | S, h) for independent sources.

    Automatically groups repeated independent claims emitted by the same source_id within
    a single world so shared reliability uncertainty is marginalized exactly via betaln.
    """
    s = np.asarray(claims, dtype=np.int8)
    sids = np.asarray(source_ids, dtype=np.int64)
    a = np.asarray(alphas, dtype=np.float64)
    b = np.asarray(betas, dtype=np.float64)
    if s.size == 0:
        return float(prior_pi)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("Beta parameters alpha and beta must be strictly positive.")

    log_p1 = float(_safe_log_prob(np.array(prior_pi)))
    log_p0 = float(_safe_log_prob(np.array(1.0 - prior_pi)))

    # Group by source_id if source_id >= 0; negative IDs are treated as distinct anonymous sources.
    processed_indices: set[int] = set()
    unique_pos_sids = np.unique(sids[sids >= 0])
    for sid in unique_pos_sids:
        idx = np.where(sids == sid)[0]
        processed_indices.update(idx.tolist())
        # All reports from the same source share its posterior Beta(alpha', beta')
        alpha_s = float(a[idx[0]])
        beta_s = float(b[idx[0]])
        n_match_1 = int(np.sum(s[idx] == 1))
        n_miss_1 = int(idx.size - n_match_1)
        n_match_0 = n_miss_1
        n_miss_0 = n_match_1
        base = betaln(alpha_s, beta_s)
        log_p1 += float(betaln(alpha_s + n_match_1, beta_s + n_miss_1) - base)
        log_p0 += float(betaln(alpha_s + n_match_0, beta_s + n_miss_0) - base)

    # Distinct anonymous reports (source_id < 0)
    for i in range(s.size):
        if i in processed_indices:
            continue
        r_bar = a[i] / (a[i] + b[i])
        log_p1 += float(np.log(r_bar if s[i] == 1 else 1.0 - r_bar))
        log_p0 += float(np.log(r_bar if s[i] == 0 else 1.0 - r_bar))

    return float(_normalize_binary_log_joint(np.array([log_p0]), np.array([log_p1]))[0])


def exact_posterior_beta_marginalized_batch(observable: ObservableBatch) -> np.ndarray:
    """Information-matched exact Bayes optimal posterior for independent worlds.

    Uses ONLY observable histories (k_i, m_i) and population Beta(alpha_0, beta_0) prior.
    Fast vectorized path when sources are distinct per world; exact grouped Beta-Binomial
    path whenever any source appears multiple times in a world.
    """
    alphas = observable.beta_alpha + observable.history_correct.astype(np.float64)
    betas = observable.beta_beta + (
        observable.history_total.astype(np.float64)
        - observable.history_correct.astype(np.float64)
    )

    # Check if every world has unique positive source_ids (fast vectorized case)
    has_repeated_source = False
    for w in range(observable.n_worlds):
        active_sids = observable.source_ids[w][observable.mask[w]]
        pos_sids = active_sids[active_sids >= 0]
        if pos_sids.size != np.unique(pos_sids).size:
            has_repeated_source = True
            break

    if not has_repeated_source:
        r_bar = np.where(observable.mask, alphas / (alphas + betas), 0.5)
        return exact_posterior_independent_batch(
            claims=observable.claims,
            reliabilities=r_bar,
            mask=observable.mask,
            prior_pi=observable.prior_pi,
        )

    out = np.empty(observable.n_worlds, dtype=np.float64)
    for w in range(observable.n_worlds):
        m = observable.mask[w]
        out[w] = exact_posterior_beta_marginalized_single(
            claims=observable.claims[w, m],
            source_ids=observable.source_ids[w, m],
            alphas=alphas[w, m],
            betas=betas[w, m],
            prior_pi=observable.prior_pi,
        )
    return out


def exact_posterior_dependent_single(
    claims: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_reliabilities: np.ndarray,
    copy_probs: np.ndarray,
    prior_pi: float = 0.5,
) -> float:
    """Exact cluster-factorized log-space posterior for Y -> Z_j -> S_{j,1:k_j}.

    Parameters
    ----------
    claims: (n,) binary claims in {0, 1}.
    cluster_ids: (n,) integer cluster identifier for each report.
    cluster_reliabilities: (n,) q_j = P(Z_j = Y | Y) for each report's cluster
        (must be constant within each cluster_id).
    copy_probs: (n,) c_{j,l} = P(S_{j,l} = Z_j | Z_j) in [0, 1].
    prior_pi: P(Y = 1) in [0, 1].
    """
    s = np.asarray(claims, dtype=np.int8)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    qs = np.asarray(cluster_reliabilities, dtype=np.float64)
    cs = np.asarray(copy_probs, dtype=np.float64)
    if s.size == 0:
        return float(prior_pi)
    if np.any((qs < 0.0) | (qs > 1.0)) or np.any((cs < 0.0) | (cs > 1.0)):
        raise ValueError("cluster_reliabilities and copy_probs must lie in [0, 1].")

    log_p1 = float(_safe_log_prob(np.array(prior_pi)))
    log_p0 = float(_safe_log_prob(np.array(1.0 - prior_pi)))

    for cid in np.unique(cids):
        idx = np.where(cids == cid)[0]
        q_vals = qs[idx]
        if not np.allclose(q_vals, q_vals[0], atol=1e-12):
            raise ValueError(
                f"Inconsistent cluster reliabilities within cluster {cid}: {q_vals}"
            )
        q = float(q_vals[0])
        s_j = s[idx]
        c_j = cs[idx]

        # Log-likelihood of reports in cluster j given Z_j = 1 and Z_j = 0
        p_s_given_z1 = np.where(s_j == 1, c_j, 1.0 - c_j)
        p_s_given_z0 = np.where(s_j == 0, c_j, 1.0 - c_j)
        ll_s_z1 = float(np.sum(_safe_log_prob(p_s_given_z1)))
        ll_s_z0 = float(np.sum(_safe_log_prob(p_s_given_z0)))

        # Marginalize Z_j in {0, 1} for Y = 1 and Y = 0
        lq = float(_safe_log_prob(np.array(q)))
        l1mq = float(_safe_log_prob(np.array(1.0 - q)))

        # P(S_j | Y=1) = q * P(S_j | Z=1) + (1-q) * P(S_j | Z=0)
        terms_y1 = np.array([lq + ll_s_z1, l1mq + ll_s_z0], dtype=np.float64)
        terms_y0 = np.array([l1mq + ll_s_z1, lq + ll_s_z0], dtype=np.float64)

        ll_j_y1 = -np.inf if np.all(np.isneginf(terms_y1)) else float(logsumexp(terms_y1))
        ll_j_y0 = -np.inf if np.all(np.isneginf(terms_y0)) else float(logsumexp(terms_y0))

        log_p1 += ll_j_y1
        log_p0 += ll_j_y0

    return float(_normalize_binary_log_joint(np.array([log_p0]), np.array([log_p1]))[0])


def exact_enumeration_posterior_dependent(
    claims: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_reliabilities: np.ndarray,
    copy_probs: np.ndarray,
    prior_pi: float = 0.5,
) -> float:
    """Brute-force 2^C enumeration over all latent Z_{1:C} assignments for oracle validation."""
    s = np.asarray(claims, dtype=np.int8)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    qs = np.asarray(cluster_reliabilities, dtype=np.float64)
    cs = np.asarray(copy_probs, dtype=np.float64)
    unique_cids = np.unique(cids)
    n_clusters = len(unique_cids)
    if n_clusters > 14:
        raise ValueError(f"Brute-force 2^C enumeration limited to C <= 14, got {n_clusters}.")
    if n_clusters == 0:
        return float(prior_pi)

    cluster_indices = [np.where(cids == cid)[0] for cid in unique_cids]
    cluster_qs = [float(qs[idx[0]]) for idx in cluster_indices]

    joint_y0: list[float] = []
    joint_y1: list[float] = []
    lp_y1 = float(_safe_log_prob(np.array(prior_pi)))
    lp_y0 = float(_safe_log_prob(np.array(1.0 - prior_pi)))

    for z_vec in itertools.product((0, 1), repeat=n_clusters):
        ll_y1 = lp_y1
        ll_y0 = lp_y0
        for j, z_val in enumerate(z_vec):
            q = cluster_qs[j]
            idx = cluster_indices[j]
            p_z_given_y1 = q if z_val == 1 else (1.0 - q)
            p_z_given_y0 = q if z_val == 0 else (1.0 - q)
            p_s_given_z = np.where(s[idx] == z_val, cs[idx], 1.0 - cs[idx])
            ll_s = float(np.sum(_safe_log_prob(p_s_given_z)))
            ll_y1 += float(_safe_log_prob(np.array(p_z_given_y1))) + ll_s
            ll_y0 += float(_safe_log_prob(np.array(p_z_given_y0))) + ll_s
        joint_y1.append(ll_y1)
        joint_y0.append(ll_y0)

    a1 = np.array(joint_y1, dtype=np.float64)
    a0 = np.array(joint_y0, dtype=np.float64)
    log_p1 = -np.inf if np.all(np.isneginf(a1)) else float(logsumexp(a1))
    log_p0 = -np.inf if np.all(np.isneginf(a0)) else float(logsumexp(a0))
    return float(_normalize_binary_log_joint(np.array([log_p0]), np.array([log_p1]))[0])


def exact_posterior_dependent_batch(
    claims: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_reliabilities: np.ndarray,
    copy_probs: np.ndarray,
    mask: np.ndarray,
    prior_pi: float = 0.5,
) -> np.ndarray:
    """Exact cluster-factorized posterior across a batch of dependent worlds."""
    w_count = claims.shape[0]
    out = np.empty(w_count, dtype=np.float64)
    for w in range(w_count):
        m = mask[w]
        out[w] = exact_posterior_dependent_single(
            claims=claims[w, m],
            cluster_ids=cluster_ids[w, m],
            cluster_reliabilities=cluster_reliabilities[w, m],
            copy_probs=copy_probs[w, m],
            prior_pi=prior_pi,
        )
    return out


def privileged_oracle_predict(
    observable: ObservableBatch,
    privileged: PrivilegedBatch,
) -> np.ndarray:
    """Privileged Oracle O1_privileged using true reliabilities, true clusters, and true prior."""
    return exact_posterior_dependent_batch(
        claims=observable.claims,
        cluster_ids=privileged.true_cluster_ids,
        cluster_reliabilities=privileged.true_reliabilities,
        copy_probs=privileged.true_copy_probs,
        mask=observable.mask,
        prior_pi=privileged.true_prior_pi,
    )


def info_matched_oracle_predict(
    observable: ObservableBatch,
    assume_independent: bool = False,
) -> np.ndarray:
    """Information-Matched Exact Bayes Optimal reference O1_info_matched.

    Uses ONLY observable fields (claims, history_correct, history_total, observed_cluster_ids,
    observed_copy_probs, prior_pi, beta_alpha, beta_beta).

    When `assume_independent=True`, computes exact Beta-marginalized inference under a
    naive conditional-independence assumption (equivalent to baseline B4).
    """
    if assume_independent:
        return exact_posterior_beta_marginalized_batch(observable)

    alphas = observable.beta_alpha + observable.history_correct.astype(np.float64)
    betas = observable.beta_beta + (
        observable.history_total.astype(np.float64)
        - observable.history_correct.astype(np.float64)
    )
    q_bar = np.where(observable.mask, alphas / (alphas + betas), 0.5)

    w_count = observable.n_worlds
    out = np.empty(w_count, dtype=np.float64)
    for w in range(w_count):
        m = observable.mask[w]
        cids = observable.observed_cluster_ids[w, m]
        # If every report is in its own singleton cluster and copy_probs == 1, independent path applies.
        if cids.size == np.unique(cids).size and np.allclose(
            observable.observed_copy_probs[w, m], 1.0
        ):
            out[w] = exact_posterior_beta_marginalized_single(
                claims=observable.claims[w, m],
                source_ids=observable.source_ids[w, m],
                alphas=alphas[w, m],
                betas=betas[w, m],
                prior_pi=observable.prior_pi,
            )
        else:
            # Within each observed cluster, average origin posterior predictive q_bar
            # (identical across reports sharing the same cluster origin).
            cluster_q = q_bar[w, m].copy()
            for cid in np.unique(cids):
                idx = np.where(cids == cid)[0]
                cluster_q[idx] = float(np.mean(cluster_q[idx]))
            out[w] = exact_posterior_dependent_single(
                claims=observable.claims[w, m],
                cluster_ids=cids,
                cluster_reliabilities=cluster_q,
                copy_probs=observable.observed_copy_probs[w, m].astype(np.float64),
                prior_pi=observable.prior_pi,
            )
    return out
