"""Exact latent provenance marginalization over dependency partitions for small tractable worlds.

Computes the exact Bayesian posterior marginalized over candidate report-dependency
structures G (set partitions of reports into latent clusters):

    P(Y = 1 | E) = sum_G P(Y = 1 | E, G) P(G | E),

subject to observable provenance constraints (must-link and cannot-link pairs induced
by reports with provenance_known == True) and a Chinese Restaurant Process (Ewens)
prior P(G; theta) over set partitions.

Tractability note: The number of unconstrained partitions of n reports is the Bell
number B_n (B_4 = 15, B_5 = 52, B_6 = 203, B_7 = 877). Exhaustive enumeration is
therefore restricted to n <= 7 active reports and serves as an exact small-world
reference motivating future amortized inference (E3/E7).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import betaln, gammaln, logsumexp

from epistemic.oracle.exact import _normalize_binary_log_joint, _safe_log_prob
from epistemic.worlds.schemas import ObservableBatch

MAX_EXACT_PARTITION_REPORTS = 7


def enumerate_set_partitions(n: int) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Yield all set partitions of {0, ..., n-1} as tuples of sorted index tuples."""
    if n < 0 or n > MAX_EXACT_PARTITION_REPORTS:
        raise ValueError(
            f"Exact set-partition enumeration supports 0 <= n <= {MAX_EXACT_PARTITION_REPORTS}, got {n}."
        )
    if n == 0:
        yield ()
        return

    def _helper(idx: int, blocks: list[list[int]]) -> Iterator[tuple[tuple[int, ...], ...]]:
        if idx == n:
            yield tuple(tuple(b) for b in blocks)
            return
        for b in blocks:
            b.append(idx)
            yield from _helper(idx + 1, blocks)
            b.pop()
        blocks.append([idx])
        yield from _helper(idx + 1, blocks)
        blocks.pop()

    yield from _helper(0, [])


def log_crp_partition_prior(partition: tuple[tuple[int, ...], ...], theta: float = 1.0) -> float:
    """Exact log prior probability of a set partition under CRP(theta) / Ewens formula."""
    if theta <= 0.0:
        raise ValueError(f"CRP concentration theta must be > 0, got {theta}.")
    n = sum(len(b) for b in partition)
    if n == 0:
        return 0.0
    k = len(partition)
    log_num = k * np.log(theta) + sum(float(gammaln(len(b))) for b in partition)
    log_den = float(gammaln(theta + n) - gammaln(theta))
    return float(log_num - log_den)


def _partition_satisfies_constraints(
    partition: tuple[tuple[int, ...], ...],
    observed_cluster_ids: np.ndarray,
    provenance_known: np.ndarray,
) -> bool:
    """Check must-link and cannot-link constraints induced by provenance_known == True reports."""
    known_idx = np.where(provenance_known)[0]
    if known_idx.size <= 1:
        return True
    block_of = {}
    for b_id, block in enumerate(partition):
        for i in block:
            block_of[i] = b_id

    for pos_a in range(len(known_idx)):
        ia = int(known_idx[pos_a])
        cid_a = int(observed_cluster_ids[ia])
        ba = block_of[ia]
        for pos_b in range(pos_a + 1, len(known_idx)):
            ib = int(known_idx[pos_b])
            cid_b = int(observed_cluster_ids[ib])
            bb = block_of[ib]
            if cid_a == cid_b and ba != bb:
                return False
            if cid_a != cid_b and ba == bb:
                return False
    return True


@dataclass(frozen=True)
class LatentGraphResult:
    """Exact marginalized posterior and structural uncertainty diagnostics for one world."""

    p_y1: float
    graph_entropy_nats: float
    map_partition_prob: float
    n_consistent_partitions: int
    effective_n_partitions: float
    map_partition: tuple[tuple[int, ...], ...]


def exact_latent_provenance_single(
    claims: np.ndarray,
    history_correct: np.ndarray,
    history_total: np.ndarray,
    observed_cluster_ids: np.ndarray,
    provenance_known: np.ndarray,
    copy_prob_prior: float = 0.90,
    observed_copy_probs: np.ndarray | None = None,
    prior_pi: float = 0.5,
    beta_alpha: float = 2.0,
    beta_beta: float = 1.5,
    crp_theta: float = 1.0,
    history_mode: Literal["shared_cluster_history", "independent_per_report_history"] = "shared_cluster_history",
) -> LatentGraphResult:
    """Exact marginalization P(Y=1 | E) = sum_G P(Y=1 | E, G) P(G | E) for n <= 7 reports.

    Parameters
    ----------
    claims: (n,) binary claims in {0, 1}.
    history_correct, history_total: (n,) observed historical track records.
    observed_cluster_ids: (n,) observed cluster IDs (used ONLY where provenance_known is True).
    provenance_known: (n,) boolean mask indicating which reports carry verified provenance links.
    copy_prob_prior: Assumed copy fidelity c for reports whose provenance is unknown.
    observed_copy_probs: Optional (n,) observed copy fidelity for provenance_known == True reports.
    prior_pi: Prior P(Y = 1).
    beta_alpha, beta_beta: Population Beta prior over cluster origin reliability q_j.
    crp_theta: Concentration parameter for CRP(theta) partition prior P(G).
    history_mode:
        - `shared_cluster_history`: Cluster reliability q_bar_j averages report Beta posterior
          means inside block j without treating identical copied histories as independent draws.
        - `independent_per_report_history`: Treats each report's (k_i, m_i) as an independent
          Binomial(m_i, q_j) draw from its cluster's shared q_j, incorporating the exact
          Beta-Binomial marginal history likelihood into P(G | E).
    """
    s = np.asarray(claims, dtype=np.int8)
    k_arr = np.asarray(history_correct, dtype=np.float64)
    m_arr = np.asarray(history_total, dtype=np.float64)
    cids = np.asarray(observed_cluster_ids, dtype=np.int64)
    pk = np.asarray(provenance_known, dtype=bool)
    n = int(s.size)

    if n == 0:
        return LatentGraphResult(
            p_y1=float(prior_pi),
            graph_entropy_nats=0.0,
            map_partition_prob=1.0,
            n_consistent_partitions=1,
            effective_n_partitions=1.0,
            map_partition=(),
        )
    if n > MAX_EXACT_PARTITION_REPORTS:
        raise ValueError(
            f"exact_latent_provenance_single requires n <= {MAX_EXACT_PARTITION_REPORTS}, got {n}."
        )

    c_eff = np.full(n, float(copy_prob_prior), dtype=np.float64)
    if observed_copy_probs is not None:
        obs_c = np.asarray(observed_copy_probs, dtype=np.float64)
        c_eff = np.where(pk, obs_c, c_eff)

    # Precompute Beta posterior means per report for shared_cluster_history mode
    r_bar_report = (beta_alpha + k_arr) / (beta_alpha + beta_beta + m_arr)
    # Precompute binomial log-combinations for independent_per_report_history mode
    log_binom_report = gammaln(m_arr + 1.0) - gammaln(k_arr + 1.0) - gammaln(m_arr - k_arr + 1.0)

    lp_y1_prior = float(_safe_log_prob(np.array(prior_pi)))
    lp_y0_prior = float(_safe_log_prob(np.array(1.0 - prior_pi)))
    base_betaln = float(betaln(beta_alpha, beta_beta))

    consistent_partitions: list[tuple[tuple[int, ...], ...]] = []
    log_joint_y1: list[float] = []
    log_joint_y0: list[float] = []
    log_evidence_g: list[float] = []

    for part in enumerate_set_partitions(n):
        if not _partition_satisfies_constraints(part, cids, pk):
            continue
        consistent_partitions.append(part)
        log_pg = log_crp_partition_prior(part, theta=crp_theta)
        ll1 = log_pg + lp_y1_prior
        ll0 = log_pg + lp_y0_prior

        for block in part:
            idx = np.array(block, dtype=np.int64)
            s_j = s[idx]
            c_j = c_eff[idx]

            if history_mode == "independent_per_report_history":
                k_sum = float(np.sum(k_arr[idx]))
                m_sum = float(np.sum(m_arr[idx]))
                log_hist_ll = float(
                    np.sum(log_binom_report[idx])
                    + betaln(beta_alpha + k_sum, beta_beta + (m_sum - k_sum))
                    - base_betaln
                )
                q_bar = (beta_alpha + k_sum) / (beta_alpha + beta_beta + m_sum)
            else:
                log_hist_ll = 0.0
                q_bar = float(np.mean(r_bar_report[idx]))

            ll_s_z1 = float(np.sum(_safe_log_prob(np.where(s_j == 1, c_j, 1.0 - c_j))))
            ll_s_z0 = float(np.sum(_safe_log_prob(np.where(s_j == 0, c_j, 1.0 - c_j))))
            lq = float(_safe_log_prob(np.array(q_bar)))
            l1mq = float(_safe_log_prob(np.array(1.0 - q_bar)))

            t1 = np.array([lq + ll_s_z1, l1mq + ll_s_z0], dtype=np.float64)
            t0 = np.array([l1mq + ll_s_z1, lq + ll_s_z0], dtype=np.float64)
            ll_j_y1 = -np.inf if np.all(np.isneginf(t1)) else float(logsumexp(t1))
            ll_j_y0 = -np.inf if np.all(np.isneginf(t0)) else float(logsumexp(t0))

            ll1 += ll_j_y1 + log_hist_ll
            ll0 += ll_j_y0 + log_hist_ll

        log_joint_y1.append(ll1)
        log_joint_y0.append(ll0)
        both = np.array([ll0, ll1], dtype=np.float64)
        log_evidence_g.append(-np.inf if np.all(np.isneginf(both)) else float(logsumexp(both)))

    if not consistent_partitions:
        raise ValueError("No set partition satisfies the observed provenance constraints.")

    arr_y1 = np.array(log_joint_y1, dtype=np.float64)
    arr_y0 = np.array(log_joint_y0, dtype=np.float64)
    arr_ev = np.array(log_evidence_g, dtype=np.float64)

    total_log_y1 = -np.inf if np.all(np.isneginf(arr_y1)) else float(logsumexp(arr_y1))
    total_log_y0 = -np.inf if np.all(np.isneginf(arr_y0)) else float(logsumexp(arr_y0))
    p_y1 = float(_normalize_binary_log_joint(np.array([total_log_y0]), np.array([total_log_y1]))[0])

    # Posterior distribution P(G | E)
    total_log_ev = float(logsumexp(arr_ev))
    post_g = np.exp(arr_ev - total_log_ev)
    pos = post_g > 0.0
    entropy = float(-np.sum(post_g[pos] * np.log(post_g[pos])))
    map_idx = int(np.argmax(post_g))

    return LatentGraphResult(
        p_y1=p_y1,
        graph_entropy_nats=max(entropy, 0.0),
        map_partition_prob=float(post_g[map_idx]),
        n_consistent_partitions=len(consistent_partitions),
        effective_n_partitions=float(np.exp(max(entropy, 0.0))),
        map_partition=consistent_partitions[map_idx],
    )


def exact_latent_provenance_batch(
    observable: ObservableBatch,
    copy_prob_prior: float = 0.90,
    crp_theta: float = 1.0,
    history_mode: Literal["shared_cluster_history", "independent_per_report_history"] = "shared_cluster_history",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run exact latent provenance marginalization across a batch of small worlds (n <= 7)."""
    w_count = observable.n_worlds
    probs = np.empty(w_count, dtype=np.float64)
    entropies = np.empty(w_count, dtype=np.float64)
    map_probs = np.empty(w_count, dtype=np.float64)
    n_parts = np.empty(w_count, dtype=np.int64)

    for w in range(w_count):
        m = observable.mask[w]
        res = exact_latent_provenance_single(
            claims=observable.claims[w, m],
            history_correct=observable.history_correct[w, m],
            history_total=observable.history_total[w, m],
            observed_cluster_ids=observable.observed_cluster_ids[w, m],
            provenance_known=observable.provenance_known[w, m],
            copy_prob_prior=copy_prob_prior,
            observed_copy_probs=observable.observed_copy_probs[w, m],
            prior_pi=observable.prior_pi,
            beta_alpha=observable.beta_alpha,
            beta_beta=observable.beta_beta,
            crp_theta=crp_theta,
            history_mode=history_mode,
        )
        probs[w] = res.p_y1
        entropies[w] = res.graph_entropy_nats
        map_probs[w] = res.map_partition_prob
        n_parts[w] = res.n_consistent_partitions

    return probs, {
        "graph_entropy_nats": entropies,
        "map_partition_prob": map_probs,
        "n_consistent_partitions": n_parts,
    }
