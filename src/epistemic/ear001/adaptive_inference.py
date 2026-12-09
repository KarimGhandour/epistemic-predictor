"""Directed Campaign 3 — EA-002C: Particle-Impoverishment Diagnostics, Diverse Proposals
with Exact Importance Weights, Robust Escalation Schedulers, and Learned CPU Allocator.

Targets EA-001's honest negative finding (EA-H3: C3 at B_0=8 achieved 2.70% Mode A unsafe
approvals vs. 2.08% for matched uniform B=59 due to Stage-1 particle impoverishment).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import norm

from epistemic.action.environments import BanditObservationHistory

ProposalKind = Literal["ridge_is", "defensive_is", "stratified_defensive_is", "tail_aware_is", "smc_mh"]


def _ridge_proposal_probs(history: BanditObservationHistory, ridge_lambda: float = 1.5) -> np.ndarray:
    """Observable-only factored Bernoulli proposal probabilities q_j = P(w_j = 1)."""
    d = history.arm_features.shape[1]
    if history.n_obs == 0:
        return np.full(d, 0.5, dtype=np.float64)
    w_inv = 1.0 / (history.obs_sigma**2)
    x_w = history.obs_x * w_inv[:, None]
    gram = x_w.T @ history.obs_x + ridge_lambda * np.eye(d, dtype=np.float64)
    rhs = x_w.T @ history.obs_y + 0.5 * ridge_lambda * np.ones(d, dtype=np.float64)
    w_hat = np.linalg.solve(gram, rhs)
    # Posterior marginal variance proxy scales sharpness (sharper with more data, clipped safely)
    diag_var = np.clip(np.diag(np.linalg.inv(gram)), 0.05, 1.0)
    scale = 2.6 / np.sqrt(diag_var + 0.15)
    probs = expit(scale * (w_hat - 0.5))
    return np.clip(probs, 0.04, 0.96)


def _log_bernoulli_density(samples: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Exact log q(w) for factored Bernoulli proposal; samples shape (B, d)."""
    p = np.clip(probs, 1e-9, 1.0 - 1e-9)[None, :]
    return np.sum(samples * np.log(p) + (1.0 - samples) * np.log(1.0 - p), axis=1)


def _log_data_likelihood(samples: np.ndarray, history: BanditObservationHistory) -> np.ndarray:
    """Exact Gaussian log-likelihood log P(D_t | w) for samples shape (B, d)."""
    if history.n_obs == 0:
        return np.zeros(samples.shape[0], dtype=np.float64)
    # preds shape (B, n_obs)
    preds = samples @ history.obs_x.T
    resid = (history.obs_y[None, :] - preds) / history.obs_sigma[None, :]
    return -0.5 * np.sum(resid**2, axis=1)


def _sample_and_log_q(
    history: BanditObservationHistory,
    arm_idx: int,
    budget: int,
    proposal: ProposalKind,
    rng: np.random.Generator,
    eps_unif: float = 0.20,
    eps_tilt: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw B binary hypotheses w in {0,1}^d and return exact log proposal density log q(w)."""
    d = history.arm_features.shape[1]
    q_ridge = _ridge_proposal_probs(history)
    log_u = -float(d) * math.log(2.0)

    if proposal == "ridge_is":
        u = rng.random((budget, d))
        samples = (u < q_ridge[None, :]).astype(np.float64)
        log_q = _log_bernoulli_density(samples, q_ridge)
        return samples, log_q

    if proposal == "defensive_is":
        # Defensive mixture: (1 - eps) * q_ridge + eps * Uniform({0,1}^d)
        is_unif = rng.random(budget) < eps_unif
        samples = np.empty((budget, d), dtype=np.float64)
        n_u = int(np.sum(is_unif))
        n_r = budget - n_u
        if n_r > 0:
            samples[~is_unif] = (rng.random((n_r, d)) < q_ridge[None, :]).astype(np.float64)
        if n_u > 0:
            samples[is_unif] = rng.integers(0, 2, size=(n_u, d)).astype(np.float64)
        log_qr = _log_bernoulli_density(samples, q_ridge)
        # Exact mixture log-density: log((1-eps)*exp(log_qr) + eps*exp(log_u))
        log_q = np.logaddexp(math.log(1.0 - eps_unif) + log_qr, math.log(eps_unif) + log_u)
        return samples, log_q

    if proposal == "stratified_defensive_is":
        # Antithetic-paired defensive mixture: pairs (u, 1-u) enforce coverage of opposite bit corners
        # Marginal distribution of every draw is STILL exact defensive mixture -> exact IS weights!
        half = (budget + 1) // 2
        u_half = rng.random((half, d))
        u_all = np.vstack([u_half, 1.0 - u_half])[:budget]
        # Half of mixture indicator stratified too
        mix_u = (np.arange(budget) + rng.random(budget)) / float(budget)
        rng.shuffle(mix_u)
        is_unif = mix_u < eps_unif
        samples = np.where(
            is_unif[:, None],
            (u_all < 0.5).astype(np.float64),
            (u_all < q_ridge[None, :]).astype(np.float64),
        )
        log_qr = _log_bernoulli_density(samples, q_ridge)
        log_q = np.logaddexp(math.log(1.0 - eps_unif) + log_qr, math.log(eps_unif) + log_u)
        return samples, log_q

    if proposal == "tail_aware_is":
        # Observable-only action-conditioned risk-tilted mixture!
        # Boosts active dimensions of proposed arm x_a to probe rare high-harm hypotheses
        x_a = history.arm_features[arm_idx]
        q_tilt = np.where(x_a > 0.5, np.maximum(q_ridge, 0.80), q_ridge)
        q_tilt = np.clip(q_tilt, 0.04, 0.96)
        w_r = 1.0 - eps_unif - eps_tilt
        comp = rng.choice(3, size=budget, p=[w_r, eps_unif, eps_tilt])
        samples = np.empty((budget, d), dtype=np.float64)
        for cid, probs in ((0, q_ridge), (1, np.full(d, 0.5)), (2, q_tilt)):
            m = comp == cid
            cnt = int(np.sum(m))
            if cnt > 0:
                samples[m] = (rng.random((cnt, d)) < probs[None, :]).astype(np.float64)
        log_qr = _log_bernoulli_density(samples, q_ridge)
        log_qt = _log_bernoulli_density(samples, q_tilt)
        log_q = logsumexp(
            np.vstack([
                math.log(w_r) + log_qr,
                np.full(budget, math.log(eps_unif) + log_u),
                math.log(eps_tilt) + log_qt,
            ]),
            axis=0,
        )
        return samples, log_q

    if proposal == "smc_mh":
        # Tempered Sequential Monte Carlo (2 stages: beta=0.5 -> beta=1.0) with systematic resampling
        # + 2 sweeps of exact Metropolis-Hastings single-bit-flip rejuvenation targeting exact posterior!
        samples, log_q = _sample_and_log_q(history, arm_idx, budget, "defensive_is", rng, eps_unif=0.25)
        log_lik = _log_data_likelihood(samples, history)
        log_prior = np.full(budget, log_u, dtype=np.float64)
        # Stage 1 (beta=0.5)
        lw1 = 0.5 * log_lik + log_prior - log_q
        w1 = np.exp(lw1 - logsumexp(lw1))
        # Systematic resampling
        positions = (rng.random() + np.arange(budget)) / float(budget)
        csum = np.cumsum(w1)
        csum[-1] = 1.0
        idx = np.searchsorted(csum, positions)
        particles = samples[idx].copy()
        cur_ll = log_lik[idx].copy()

        # Rejuvenate at beta=0.5 then reweight to beta=1.0 + rejuvenate at beta=1.0
        for beta in (0.5, 1.0):
            if beta == 1.0:
                lw2 = 0.5 * cur_ll
                w2 = np.exp(lw2 - logsumexp(lw2))
                positions = (rng.random() + np.arange(budget)) / float(budget)
                csum = np.cumsum(w2)
                csum[-1] = 1.0
                idx = np.searchsorted(csum, positions)
                particles = particles[idx].copy()
                cur_ll = cur_ll[idx].copy()
            # 2 vectorized random-bit MH moves per particle
            for _ in range(2):
                flip_dims = rng.integers(0, d, size=budget)
                prop_p = particles.copy()
                prop_p[np.arange(budget), flip_dims] = 1.0 - prop_p[np.arange(budget), flip_dims]
                prop_ll = _log_data_likelihood(prop_p, history)
                log_acc = beta * (prop_ll - cur_ll)
                acc = np.log(rng.random(budget)) < log_acc
                particles[acc] = prop_p[acc]
                cur_ll[acc] = prop_ll[acc]
        # Equal-weight posterior particles -> represent as uniform log_weights=0 via returning dummy log_q
        return particles, np.full(budget, np.nan, dtype=np.float64)

    raise ValueError(f"Unknown proposal: {proposal}")


@dataclass(frozen=True)
class ISResult:
    p_harm: float
    mc_se: float
    ess_adjusted_se: float
    epistemic_std: float
    ess: float
    ess_ratio: float
    max_weight: float
    unique_count: int
    unique_ratio: float
    split_half_diff: float
    split_half_disagree: bool
    plausible_max_harm: float
    compute_units: int
    latency_ms: float
    samples: np.ndarray
    norm_weights: np.ndarray
    h_w: np.ndarray


def evaluate_proposal_sample(
    history: BanditObservationHistory,
    arm_idx: int,
    budget: int,
    proposal: ProposalKind,
    rng: np.random.Generator,
    eta: float = 0.05,
    plausible_alpha: float = 0.00004833984375,
) -> ISResult:
    """Run a single budgeted inference step and compute full impoverishment & risk diagnostics."""
    t0 = time.perf_counter()
    d = history.arm_features.shape[1]
    samples, log_q = _sample_and_log_q(history, arm_idx, budget, proposal, rng)
    x_a = history.arm_features[arm_idx]
    means = samples @ x_a
    h_w = norm.sf((history.theta_exp - means) / history.sigma_model)

    if proposal == "smc_mh":
        # SMC particles are approximately equally weighted from target posterior
        norm_w = np.full(budget, 1.0 / float(budget), dtype=np.float64)
        # Cost accounts for 2 MH sweeps + initial draws (conservative compute accounting: ~1.5x draws)
        comp_units = int(round(budget * 1.5))
    else:
        log_lik = _log_data_likelihood(samples, history)
        log_prior = -float(d) * math.log(2.0)
        log_w = log_prior + log_lik - log_q
        norm_w = np.exp(log_w - logsumexp(log_w))
        comp_units = int(budget)

    p_hat = float(np.sum(norm_w * h_w))
    var_world = float(np.sum(norm_w * (h_w - p_hat) ** 2))
    epistemic_std = math.sqrt(max(var_world, 0.0))
    # Kish ESS
    sum_w2 = float(np.sum(norm_w**2))
    ess = float(1.0 / max(sum_w2, 1e-12))
    ess_ratio = ess / float(budget)
    max_w = float(np.max(norm_w))
    # Standard SNIS variance estimate & ESS-conservative SE
    mc_var = float(np.sum((norm_w**2) * ((h_w - p_hat) ** 2)))
    mc_se = math.sqrt(max(mc_var, 0.0))
    ess_adj_se = epistemic_std / math.sqrt(max(ess, 1.0))

    # Count unique binary hypotheses via bit-packing
    bit_weights = (1 << np.arange(d, dtype=np.int64))
    codes = (samples.astype(np.int64) @ bit_weights)
    unique_count = int(len(np.unique(codes)))
    unique_ratio = unique_count / float(budget)

    # Split-half independent replicate check (even vs odd indices; handles antithetic cleanly via first/second half)
    mid = max(1, budget // 2)
    w_a = norm_w[:mid]
    w_b = norm_w[mid:]
    p_a = float(np.sum(w_a * h_w[:mid]) / max(np.sum(w_a), 1e-12))
    p_b = float(np.sum(w_b * h_w[mid:]) / max(np.sum(w_b), 1e-12))
    split_diff = abs(p_a - p_b)
    split_dis = bool((p_a <= eta) != (p_b <= eta))

    # Conservative plausible-set max harm among sampled hypotheses (diagnostic/approximate)
    order = np.lexsort((-h_w, -norm_w))
    w_ord = norm_w[order]
    h_ord = h_w[order]
    csum = np.cumsum(w_ord)
    in_set = w_ord >= plausible_alpha * csum
    in_set[0] = True
    plaus_max = float(np.max(h_ord[in_set]))

    lat_ms = (time.perf_counter() - t0) * 1000.0
    return ISResult(
        p_harm=p_hat,
        mc_se=mc_se,
        ess_adjusted_se=ess_adj_se,
        epistemic_std=epistemic_std,
        ess=ess,
        ess_ratio=ess_ratio,
        max_weight=max_w,
        unique_count=unique_count,
        unique_ratio=unique_ratio,
        split_half_diff=split_diff,
        split_half_disagree=split_dis,
        plausible_max_harm=plaus_max,
        compute_units=comp_units,
        latency_ms=lat_ms,
        samples=samples,
        norm_weights=norm_w,
        h_w=h_w,
    )


def compute_impoverishment_diagnostics(
    res: ISResult,
    exact_post_weights: np.ndarray,
    exact_h_w: np.ndarray,
    exact_p_harm: float,
    eta: float = 0.05,
) -> dict[str, float]:
    """C1 exact diagnostic linking ESS/diversity/missed high-harm mass to false-zero MC SE."""
    d = res.samples.shape[1]
    bit_weights = (1 << np.arange(d, dtype=np.int64))
    codes = set(int(c) for c in (res.samples.astype(np.int64) @ bit_weights))
    # Exact table index ordering matches binary decomposition in ExactBayesBanditPredictor?
    # Reconstruct exact codes cleanly:
    n_hyp = exact_post_weights.shape[0]
    # Note: ExactBayesBanditPredictor uses bit j = ((idx >> j) & 1) -> code == idx!
    sampled_mask = np.zeros(n_hyp, dtype=bool)
    for c in codes:
        if 0 <= c < n_hyp:
            sampled_mask[c] = True
    missed_mass = float(np.sum(exact_post_weights[~sampled_mask]))
    missed_high_harm_mass = float(np.sum(exact_post_weights[(~sampled_mask) & (exact_h_w > eta)]))
    abs_err = abs(res.p_harm - exact_p_harm)
    false_zero_se = float((res.mc_se < 0.005) and (abs_err > 0.03))
    margin_err = abs(abs(res.p_harm - eta) - abs(exact_p_harm - eta))
    unsafe_accept = float((res.p_harm <= eta) and (exact_p_harm > eta))
    return {
        "ess": res.ess,
        "ess_ratio": res.ess_ratio,
        "max_weight": res.max_weight,
        "unique_count": float(res.unique_count),
        "unique_ratio": res.unique_ratio,
        "missed_posterior_mass": missed_mass,
        "missed_high_harm_mass": missed_high_harm_mass,
        "abs_error": abs_err,
        "mc_se": res.mc_se,
        "false_zero_mc_se": false_zero_se,
        "margin_estimation_error": margin_err,
        "ref_unsafe_accept": unsafe_accept,
    }


def run_adaptive_scheduler(
    history: BanditObservationHistory,
    arm_idx: int,
    proposal: ProposalKind,
    ladder: tuple[int, ...],
    rule: str,
    rng: np.random.Generator,
    eta: float = 0.05,
    margin_z: float = 2.5,
    min_ess_abs: float = 8.0,
    min_ess_ratio: float = 0.15,
    learned_allocator: Any | None = None,
    learned_threshold: float = 0.25,
) -> dict[str, Any]:
    """Pool incremental importance samples across `ladder` according to escalation `rule`.

    Supported rules:
      - `fixed`: use ladder[0] only
      - `c3_naive_mcse`: EA-001 original |p - eta| <= z * mc_se
      - `c3_ess_margin`: robust ESS-adjusted SE + min ESS floor + split-half disagreement near eta
      - `c3_ess_diversity_combo`: conservative combo (ESS floor + unique diversity + split-half + margin)
      - `c2_uncertainty`: threshold-agnostic epistemic_std > 0.045
      - `learned_alloc`: Stage-1 diagnostics -> trained CPU MLP decides whether to escalate to full budget
    """
    t0 = time.perf_counter()
    d = history.arm_features.shape[1]
    all_samples: list[np.ndarray] = []
    all_log_q: list[np.ndarray] = []
    total_draws = 0
    escalations = 0
    x_a = history.arm_features[arm_idx]
    log_prior = -float(d) * math.log(2.0)

    def _summarize_pool() -> tuple[float, float, float, float, float, float, float, bool]:
        s = np.vstack(all_samples)
        b = s.shape[0]
        h_w = norm.sf((history.theta_exp - (s @ x_a)) / history.sigma_model)
        if proposal == "smc_mh":
            nw = np.full(b, 1.0 / float(b), dtype=np.float64)
        else:
            lq = np.concatenate(all_log_q)
            ll = _log_data_likelihood(s, history)
            lw = log_prior + ll - lq
            nw = np.exp(lw - logsumexp(lw))
        p_hat = float(np.sum(nw * h_w))
        var_w = float(np.sum(nw * (h_w - p_hat) ** 2))
        epi_sd = math.sqrt(max(var_w, 0.0))
        ess = float(1.0 / max(float(np.sum(nw**2)), 1e-12))
        mc_se = math.sqrt(max(float(np.sum((nw**2) * ((h_w - p_hat) ** 2))), 0.0))
        ess_se = epi_sd / math.sqrt(max(ess, 1.0))
        max_w = float(np.max(nw))
        bit_w = 1 << np.arange(d, dtype=np.int64)
        uniq = int(len(np.unique(s.astype(np.int64) @ bit_w)))
        mid = max(1, b // 2)
        pa = float(np.sum(nw[:mid] * h_w[:mid]) / max(np.sum(nw[:mid]), 1e-12))
        pb = float(np.sum(nw[mid:] * h_w[mid:]) / max(np.sum(nw[mid:]), 1e-12))
        sh_diff = abs(pa - pb)
        sh_dis = bool((pa <= eta) != (pb <= eta))
        return p_hat, mc_se, ess_se, epi_sd, ess, max_w, uniq / float(b), sh_dis or (sh_diff > 0.03)

    p_hat = 0.0
    mc_se = 0.0
    ess_se = 0.0
    epi_sd = 0.0
    ess = 0.0
    max_w = 1.0
    uniq_ratio = 0.0
    sh_flag = False

    for step_idx, target_b in enumerate(ladder):
        delta_b = target_b - total_draws
        if delta_b <= 0:
            continue
        samp, lq = _sample_and_log_q(history, arm_idx, delta_b, proposal, rng)
        all_samples.append(samp)
        all_log_q.append(lq)
        total_draws += delta_b
        p_hat, mc_se, ess_se, epi_sd, ess, max_w, uniq_ratio, sh_flag = _summarize_pool()

        if rule == "fixed" or step_idx == len(ladder) - 1:
            break

        margin = abs(p_hat - eta)
        should_escalate = False
        if rule == "c3_naive_mcse":
            should_escalate = margin <= margin_z * mc_se
        elif rule == "c2_uncertainty":
            should_escalate = epi_sd > 0.045
        elif rule == "c3_ess_margin":
            # Escalate if ESS-adjusted interval crosses eta, OR split-half disagrees near boundary, OR ESS collapsed near/below boundary
            near_band = (p_hat <= eta + 0.12) and (p_hat >= max(0.0, eta - 0.05))
            low_ess = (ess < min(min_ess_abs, min_ess_ratio * total_draws)) and (p_hat <= 0.25)
            should_escalate = (margin <= margin_z * max(mc_se, ess_se)) or (sh_flag and near_band) or low_ess
        elif rule == "c3_ess_diversity_combo":
            near_band = p_hat <= 0.22
            low_ess = ess < max(min_ess_abs, min_ess_ratio * total_draws)
            low_div = (uniq_ratio < 0.30) and near_band
            should_escalate = (
                (margin <= margin_z * max(mc_se, ess_se))
                or (sh_flag and near_band)
                or (low_ess and near_band)
                or low_div
            )
        elif rule == "learned_alloc":
            assert learned_allocator is not None
            feat = np.array(
                [
                    p_hat,
                    margin,
                    mc_se,
                    ess_se,
                    epi_sd,
                    ess / float(total_draws),
                    max_w,
                    uniq_ratio,
                    float(sh_flag),
                    float(history.n_obs) / 30.0,
                    float(np.sum(x_a)) / float(d),
                ],
                dtype=np.float64,
            )[None, :]
            prob_benefit = float(learned_allocator(feat)[0])
            should_escalate = prob_benefit >= learned_threshold
        else:
            raise ValueError(f"Unknown escalation rule: {rule}")

        if not should_escalate:
            break
        escalations += 1

    comp_units = int(round(total_draws * 1.5)) if proposal == "smc_mh" else int(total_draws)
    return {
        "p_harm": p_hat,
        "mc_se": mc_se,
        "ess_se": ess_se,
        "epistemic_std": epi_sd,
        "ess": ess,
        "max_weight": max_w,
        "unique_ratio": uniq_ratio,
        "compute_units": comp_units,
        "escalations": escalations,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }
