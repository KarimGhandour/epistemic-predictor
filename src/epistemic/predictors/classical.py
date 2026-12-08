"""Classical baselines: Majority Vote (B0a), Smoothed Vote (B0b), Dawid-Skene EM (B3_DS), Empirical Bayes (B3_EB / B4)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, logsumexp

from epistemic.oracle.exact import exact_posterior_independent_batch
from epistemic.worlds.schemas import ObservableBatch


class EpistemicPredictor(ABC):
    """Base interface enforcing ObservableBatch-only prediction (anti-leakage boundary)."""

    name: str
    information_regime: str

    @abstractmethod
    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> EpistemicPredictor:
        """Fit predictor parameters strictly on training data."""

    @abstractmethod
    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        """Predict P(Y = 1 | observable evidence) of shape (W,) in [0, 1]."""

    @property
    def contains_neural_component(self) -> bool:
        """Return True iff this predictor includes any learned neural network component."""
        return False

    @abstractmethod
    def count_parameters(self) -> int:
        """Return number of fitted scalar parameters."""


class MajorityVotePredictor(EpistemicPredictor):
    """B0a: Hard majority vote (decision baseline; NOT a calibrated probability distribution)."""

    name = "B0a_majority_vote"
    information_regime = "raw_claims_only"

    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> MajorityVotePredictor:
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        counts = np.sum(obs.mask, axis=1).astype(np.float64)
        ones = np.sum(np.where(obs.mask, obs.claims, 0), axis=1).astype(np.float64)
        frac = np.where(counts > 0, ones / np.maximum(counts, 1.0), 0.5)
        out = np.where(frac > 0.5, 1.0, np.where(frac < 0.5, 0.0, 0.5))
        return out.astype(np.float64)

    def count_parameters(self) -> int:
        return 0


class SmoothedVoteFrequencyPredictor(EpistemicPredictor):
    """B0b: Laplace-smoothed claim frequency (probabilistic companion to majority vote)."""

    name = "B0b_smoothed_freq"
    information_regime = "raw_claims_only"

    def __init__(self, smoothing_lambda: float = 1.0) -> None:
        self.smoothing_lambda = float(smoothing_lambda)

    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> SmoothedVoteFrequencyPredictor:
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        counts = np.sum(obs.mask, axis=1).astype(np.float64)
        ones = np.sum(np.where(obs.mask, obs.claims, 0), axis=1).astype(np.float64)
        lam = self.smoothing_lambda
        return ((ones + lam) / (counts + 2.0 * lam)).astype(np.float64)

    def count_parameters(self) -> int:
        return 1


class DawidSkenePredictor(EpistemicPredictor):
    """B3_DS: Classical unsupervised Dawid-Skene (1979) EM estimator over seen source IDs.

    Estimates per-source sensitivity P(S=1 | Y=1) and specificity P(S=0 | Y=0) via EM
    on the training report matrix without accessing ground-truth labels train_y.
    Label-flip symmetry is broken by initializing E-step posteriors from smoothed majority vote.
    Unseen sources at evaluation time fall back to the learned population mean rates.
    """

    name = "B3_dawid_skene"
    information_regime = "claims_and_source_id_unsupervised"

    def __init__(
        self,
        max_iter: int = 50,
        tol: float = 1e-6,
        dirichlet_prior_correct: float = 1.5,
        dirichlet_prior_wrong: float = 1.0,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_c = dirichlet_prior_correct
        self.alpha_w = dirichlet_prior_wrong
        self.pi_hat: float = 0.5
        self.source_to_idx: dict[int, int] = {}
        self.sens: np.ndarray = np.array([], dtype=np.float64)  # P(S=1 | Y=1)
        self.spec: np.ndarray = np.array([], dtype=np.float64)  # P(S=0 | Y=0)
        self.default_sens: float = 0.55
        self.default_spec: float = 0.55

    def fit(self, train_obs: ObservableBatch, train_y: np.ndarray | None = None) -> DawidSkenePredictor:
        del train_y  # Strictly unsupervised: ignores ground-truth training labels.
        active = train_obs.mask
        sids = train_obs.source_ids[active]
        unique_sids = np.unique(sids[sids >= 0])
        self.source_to_idx = {int(s): idx for idx, s in enumerate(unique_sids)}
        n_src = len(unique_sids)
        if n_src == 0:
            return self

        w_idx, r_idx = np.where(active & (train_obs.source_ids >= 0))
        claims_flat = train_obs.claims[w_idx, r_idx].astype(np.float64)
        src_flat = np.array([self.source_to_idx[int(train_obs.source_ids[w, r])] for w, r in zip(w_idx, r_idx, strict=True)], dtype=np.int64)

        n_worlds = train_obs.n_worlds
        # Majority-vote initialization breaks (Y, r) <-> (1-Y, 1-r) identifiability symmetry
        counts = np.sum(active, axis=1).astype(np.float64)
        ones = np.sum(np.where(active, train_obs.claims, 0), axis=1).astype(np.float64)
        q_y1 = np.clip((ones + 0.5) / (counts + 1.0), 0.05, 0.95)

        sens = np.full(n_src, 0.6, dtype=np.float64)
        spec = np.full(n_src, 0.6, dtype=np.float64)
        pi_hat = float(np.mean(q_y1))

        for _ in range(self.max_iter):
            # M-step: closed-form expected counts per source with weak Beta smoothing
            w_y1 = q_y1[w_idx]
            w_y0 = 1.0 - w_y1

            num_sens = np.bincount(src_flat, weights=w_y1 * claims_flat, minlength=n_src)
            den_sens = np.bincount(src_flat, weights=w_y1, minlength=n_src)
            num_spec = np.bincount(src_flat, weights=w_y0 * (1.0 - claims_flat), minlength=n_src)
            den_spec = np.bincount(src_flat, weights=w_y0, minlength=n_src)

            new_sens = np.clip(
                (num_sens + self.alpha_c) / (den_sens + self.alpha_c + self.alpha_w),
                1e-4,
                1.0 - 1e-4,
            )
            new_spec = np.clip(
                (num_spec + self.alpha_c) / (den_spec + self.alpha_c + self.alpha_w),
                1e-4,
                1.0 - 1e-4,
            )
            new_pi = float(np.clip(np.mean(q_y1), 1e-4, 1.0 - 1e-4))

            # E-step: compute log-posteriors across worlds
            lp1_contrib = np.where(
                claims_flat == 1.0, np.log(new_sens[src_flat]), np.log(1.0 - new_sens[src_flat])
            )
            lp0_contrib = np.where(
                claims_flat == 0.0, np.log(new_spec[src_flat]), np.log(1.0 - new_spec[src_flat])
            )
            log_p1 = np.full(n_worlds, np.log(new_pi), dtype=np.float64)
            log_p0 = np.full(n_worlds, np.log(1.0 - new_pi), dtype=np.float64)
            np.add.at(log_p1, w_idx, lp1_contrib)
            np.add.at(log_p0, w_idx, lp0_contrib)

            lse = logsumexp(np.stack([log_p0, log_p1], axis=-1), axis=-1)
            new_q_y1 = np.exp(log_p1 - lse)

            delta = max(
                float(np.max(np.abs(new_sens - sens))),
                float(np.max(np.abs(new_spec - spec))),
                abs(new_pi - pi_hat),
            )
            sens, spec, pi_hat, q_y1 = new_sens, new_spec, new_pi, new_q_y1
            if delta < self.tol:
                break

        self.sens = sens
        self.spec = spec
        self.pi_hat = pi_hat
        self.default_sens = float(np.mean(sens))
        self.default_spec = float(np.mean(spec))
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        n_worlds = obs.n_worlds
        log_p1 = np.full(n_worlds, np.log(self.pi_hat), dtype=np.float64)
        log_p0 = np.full(n_worlds, np.log(1.0 - self.pi_hat), dtype=np.float64)

        for w in range(n_worlds):
            m = obs.mask[w]
            claims_w = obs.claims[w, m]
            sids_w = obs.source_ids[w, m]
            for s_val, sid in zip(claims_w, sids_w, strict=True):
                idx = self.source_to_idx.get(int(sid), -1)
                if idx >= 0:
                    se = self.sens[idx]
                    sp = self.spec[idx]
                else:
                    se = self.default_sens
                    sp = self.default_spec
                log_p1[w] += np.log(se if s_val == 1 else (1.0 - se))
                log_p0[w] += np.log(sp if s_val == 0 else (1.0 - sp))

        lse = logsumexp(np.stack([log_p0, log_p1], axis=-1), axis=-1)
        return np.exp(log_p1 - lse)

    def count_parameters(self) -> int:
        # 2 rates (sens, spec) per seen source + 1 class prior pi_hat
        return int(2 * len(self.source_to_idx) + 1)


class EmpiricalBayesIndependentPredictor(EpistemicPredictor):
    """B3_EB / B4: Empirical-Bayes reliability-weighted predictor assuming conditional independence.

    Fits population Beta(alpha_hat, beta_hat) by maximum marginal Beta-Binomial likelihood
    on observed training histories (k_i, m_i), and class prior pi_hat on training labels.
    Predicts via exact independent Bayesian log-odds using posterior mean reliability
    r_hat_i = (alpha_hat + k_i) / (alpha_hat + beta_hat + m_i).
    Serves as classical probabilistic baseline B3_EB in E1 and naive-independence baseline B4 in E2.
    """

    name = "B3_EB_indep_bayes"
    information_regime = "claims_and_history_independent_assumption"

    def __init__(self, name: str | None = None) -> None:
        if name is not None:
            self.name = name
        self.alpha_hat: float = 1.0
        self.beta_hat: float = 1.0
        self.pi_hat: float = 0.5

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> EmpiricalBayesIndependentPredictor:
        if train_y is not None:
            self.pi_hat = float(np.clip(np.mean(train_y), 1e-4, 1.0 - 1e-4))
        else:
            self.pi_hat = float(train_obs.prior_pi)

        valid = train_obs.mask & (train_obs.history_total > 0)
        k = train_obs.history_correct[valid].astype(np.float64)
        m = train_obs.history_total[valid].astype(np.float64)
        if k.size == 0:
            self.alpha_hat, self.beta_hat = 1.0, 1.0
            return self

        # Fit (alpha, beta) via Beta-Binomial marginal MLE in log-parameter space
        def neg_log_lik(log_ab: np.ndarray) -> float:
            a = float(np.exp(np.clip(log_ab[0], -5.0, 5.0)))
            b = float(np.exp(np.clip(log_ab[1], -5.0, 5.0)))
            ll = betaln(a + k, b + (m - k)) - betaln(a, b)
            return float(-np.mean(ll))

        res = minimize(neg_log_lik, x0=np.array([0.5, 0.5]), method="BFGS")
        self.alpha_hat = float(np.exp(np.clip(res.x[0], -5.0, 5.0)))
        self.beta_hat = float(np.exp(np.clip(res.x[1], -5.0, 5.0)))
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        k = obs.history_correct.astype(np.float64)
        m = obs.history_total.astype(np.float64)
        r_hat = np.where(
            obs.mask,
            (self.alpha_hat + k) / (self.alpha_hat + self.beta_hat + m),
            0.5,
        )
        return exact_posterior_independent_batch(
            claims=obs.claims,
            reliabilities=r_hat,
            mask=obs.mask,
            prior_pi=self.pi_hat,
        )

    def count_parameters(self) -> int:
        # Three fitted scalar hyperparameters: (pi_hat, alpha_hat, beta_hat)
        return 3


class ClassicalClusterBayesPredictor(EpistemicPredictor):
    """B5: Classical dependence-aware Empirical Bayes predictor using observed provenance.

    Fits population prior (pi_hat, alpha_hat, beta_hat) via Beta-Binomial marginal MLE on
    cluster-deduplicated training histories (preventing large clusters from overweighting
    their origin's history). When `fit_copy_prob=False`, uses observable `observed_copy_probs`
    directly (mathematically equivalent to O2_single_world as fitted hyperparameters converge
    to true simulator priors). When `fit_copy_prob=True`, ignores `observed_copy_probs` and
    estimates scalar copy fidelity c_hat from within-cluster pairwise claim agreement on train.
    """

    name = "B5_classical_cluster_bayes"
    information_regime = "claims_history_and_observed_provenance_classical"

    def __init__(
        self,
        name: str | None = None,
        fit_copy_prob: bool = False,
        respect_provenance_known: bool = True,
    ) -> None:
        if name is not None:
            self.name = name
        elif fit_copy_prob:
            self.name = "B5_fitted_copy_cluster_bayes"
        self.fit_copy_prob = fit_copy_prob
        self.respect_provenance_known = respect_provenance_known
        self.alpha_hat: float = 1.0
        self.beta_hat: float = 1.0
        self.pi_hat: float = 0.5
        self.c_hat: float = 0.95

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> ClassicalClusterBayesPredictor:
        if train_y is not None:
            self.pi_hat = float(np.clip(np.mean(train_y), 1e-4, 1.0 - 1e-4))
        else:
            self.pi_hat = float(train_obs.prior_pi)

        # Deduplicate histories per observed cluster so duplicated copies do not overweight Beta MLE
        k_list: list[float] = []
        m_list: list[float] = []
        agree_pairs = 0.0
        total_pairs = 0.0

        for w in range(train_obs.n_worlds):
            mask_w = train_obs.mask[w]
            cids = train_obs.observed_cluster_ids[w, mask_w]
            pk = train_obs.provenance_known[w, mask_w]
            ks = train_obs.history_correct[w, mask_w].astype(np.float64)
            ms = train_obs.history_total[w, mask_w].astype(np.float64)
            claims = train_obs.claims[w, mask_w]

            # Known clusters deduplicated; unknown-provenance reports contribute once each
            known_idx = np.where(pk)[0]
            if known_idx.size > 0:
                for cid in np.unique(cids[known_idx]):
                    idx = known_idx[cids[known_idx] == cid]
                    m_c = float(np.mean(ms[idx]))
                    k_c = float(np.mean(ks[idx]))
                    if m_c > 0.0:
                        k_list.append(k_c)
                        m_list.append(m_c)
                    if idx.size >= 2:
                        n_ones = float(np.sum(claims[idx] == 1))
                        n_zeros = float(idx.size - n_ones)
                        sz = float(idx.size)
                        agree_pairs += 0.5 * (n_ones * (n_ones - 1.0) + n_zeros * (n_zeros - 1.0))
                        total_pairs += 0.5 * sz * (sz - 1.0)
            unk_idx = np.where(~pk)[0]
            for i in unk_idx:
                if ms[i] > 0.0:
                    k_list.append(float(ks[i]))
                    m_list.append(float(ms[i]))

        if k_list:
            k_arr = np.array(k_list, dtype=np.float64)
            m_arr = np.array(m_list, dtype=np.float64)

            def neg_log_lik(log_ab: np.ndarray) -> float:
                a = float(np.exp(np.clip(log_ab[0], -5.0, 5.0)))
                b = float(np.exp(np.clip(log_ab[1], -5.0, 5.0)))
                ll = betaln(a + k_arr, b + (m_arr - k_arr)) - betaln(a, b)
                return float(-np.mean(ll))

            res = minimize(neg_log_lik, x0=np.array([0.5, 0.5]), method="BFGS")
            self.alpha_hat = float(np.exp(np.clip(res.x[0], -5.0, 5.0)))
            self.beta_hat = float(np.exp(np.clip(res.x[1], -5.0, 5.0)))
        else:
            self.alpha_hat, self.beta_hat = 1.0, 1.0

        # Method-of-moments copy fidelity estimator from pairwise agreement:
        # P(S_a = S_b | same cluster) = c^2 + (1-c)^2 => c = 0.5 + 0.5 * sqrt(max(0, 2*p_agree - 1))
        if total_pairs > 0.0:
            p_agree = float(agree_pairs / total_pairs)
            self.c_hat = float(np.clip(0.5 + 0.5 * np.sqrt(max(0.0, 2.0 * p_agree - 1.0)), 0.501, 0.9999))
        else:
            self.c_hat = 0.95
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        from epistemic.oracle.exact import exact_posterior_dependent_single

        k_arr = obs.history_correct.astype(np.float64)
        m_arr = obs.history_total.astype(np.float64)
        q_bar = np.where(
            obs.mask,
            (self.alpha_hat + k_arr) / (self.alpha_hat + self.beta_hat + m_arr),
            0.5,
        )

        out = np.empty(obs.n_worlds, dtype=np.float64)
        for w in range(obs.n_worlds):
            mask_w = obs.mask[w]
            claims = obs.claims[w, mask_w]
            cids = obs.observed_cluster_ids[w, mask_w].copy()
            pk = obs.provenance_known[w, mask_w]
            cprobs = (
                np.full(claims.size, self.c_hat, dtype=np.float64)
                if self.fit_copy_prob
                else obs.observed_copy_probs[w, mask_w].astype(np.float64).copy()
            )
            if self.respect_provenance_known:
                next_cid = int(np.max(cids)) + 1 if cids.size > 0 else 0
                for idx in range(len(cids)):
                    if not pk[idx]:
                        cids[idx] = next_cid
                        next_cid += 1
                        cprobs[idx] = 1.0

            cluster_q = q_bar[w, mask_w].copy()
            for cid in np.unique(cids):
                idx = np.where(cids == cid)[0]
                cluster_q[idx] = float(np.mean(cluster_q[idx]))

            out[w] = exact_posterior_dependent_single(
                claims=claims,
                cluster_ids=cids,
                cluster_reliabilities=cluster_q,
                copy_probs=cprobs,
                prior_pi=self.pi_hat,
            )
        return out

    def count_parameters(self) -> int:
        return 4 if self.fit_copy_prob else 3


class RobustShiftBayesPredictor(EpistemicPredictor):
    """B6: Conservative Bayesian mixture modeling latent source reliability drift.

    Replaces the stationary Beta posterior predictive reliability q_bar_j with a
    two-component mixture: with probability (1 - drift_prob) the source remains
    stationary at q_bar_j, and with probability `drift_prob` its current reliability
    reverts to an uninformative/shifted prior (default r_drift = 0.50).
    In expectation this shrinks effective cluster reliability toward 0.5:
        q_eff = (1 - drift_prob) * q_bar + drift_prob * r_drift,
    trading modest stationary sharpness for lower overconfidence under silent shift.
    """

    name = "B6_robust_shift_bayes"
    information_regime = "claims_history_provenance_robust_drift_mixture"

    def __init__(
        self,
        drift_prob: float = 0.15,
        r_drift: float = 0.50,
        use_clusters: bool = True,
        name: str | None = None,
    ) -> None:
        if not (0.0 <= drift_prob <= 1.0):
            raise ValueError(f"drift_prob must lie in [0, 1], got {drift_prob}")
        self.drift_prob = float(drift_prob)
        self.r_drift = float(r_drift)
        self.use_clusters = use_clusters
        if name is not None:
            self.name = name
        else:
            self.name = f"B6_robust_shift_g{int(round(drift_prob * 100)):02d}"
        self._base = ClassicalClusterBayesPredictor(fit_copy_prob=False)

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> RobustShiftBayesPredictor:
        self._base.fit(train_obs, train_y)
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        from epistemic.oracle.exact import exact_posterior_dependent_single

        k_arr = obs.history_correct.astype(np.float64)
        m_arr = obs.history_total.astype(np.float64)
        q_stat = (self._base.alpha_hat + k_arr) / (
            self._base.alpha_hat + self._base.beta_hat + m_arr
        )
        # Exact marginalization over Bernoulli(drift_prob) indicator per independent cluster
        q_eff = np.where(
            obs.mask,
            (1.0 - self.drift_prob) * q_stat + self.drift_prob * self.r_drift,
            0.5,
        )
        if not self.use_clusters:
            return exact_posterior_independent_batch(
                claims=obs.claims,
                reliabilities=q_eff,
                mask=obs.mask,
                prior_pi=self._base.pi_hat,
            )

        out = np.empty(obs.n_worlds, dtype=np.float64)
        for w in range(obs.n_worlds):
            mask_w = obs.mask[w]
            claims = obs.claims[w, mask_w]
            cids = obs.observed_cluster_ids[w, mask_w].copy()
            pk = obs.provenance_known[w, mask_w]
            cprobs = obs.observed_copy_probs[w, mask_w].astype(np.float64).copy()
            next_cid = int(np.max(cids)) + 1 if cids.size > 0 else 0
            for idx in range(len(cids)):
                if not pk[idx]:
                    cids[idx] = next_cid
                    next_cid += 1
                    cprobs[idx] = 1.0
            cluster_q = q_eff[w, mask_w].copy()
            for cid in np.unique(cids):
                idx = np.where(cids == cid)[0]
                cluster_q[idx] = float(np.mean(cluster_q[idx]))
            out[w] = exact_posterior_dependent_single(
                claims=claims,
                cluster_ids=cids,
                cluster_reliabilities=cluster_q,
                copy_probs=cprobs,
                prior_pi=self._base.pi_hat,
            )
        return out

    def count_parameters(self) -> int:
        # 3 fitted Empirical Bayes params + 1 drift hyperparameter
        return 4


class HybridFallbackClusterPredictor(EpistemicPredictor):
    """Mandatory simple fallback baseline for partial/hidden provenance (Phase P3.2).

    Routes worlds based on observed provenance fraction f_known:
    - When f_known >= `provenance_threshold`, uses `primary_predictor` (e.g., B5_classical_cluster_bayes).
    - When f_known < `provenance_threshold`, falls back to `fallback_predictor` (e.g., M1_history_only
      or B6_robust_shift_bayes), or smoothly interpolates log-odds proportionally to f_known.
    """

    name = "B5_fallback_hybrid"
    information_regime = "claims_history_and_partial_provenance_hybrid_fallback"

    def __init__(
        self,
        primary_predictor: EpistemicPredictor,
        fallback_predictor: EpistemicPredictor,
        mode: str = "interpolate_logodds",
        provenance_threshold: float = 0.5,
        name: str | None = None,
    ) -> None:
        self.primary = primary_predictor
        self.fallback = fallback_predictor
        self.mode = mode
        self.provenance_threshold = float(provenance_threshold)
        if name is not None:
            self.name = name

    @property
    def contains_neural_component(self) -> bool:
        """Explicitly report whether either primary or fallback predictor is neural."""
        return bool(
            self.primary.contains_neural_component or self.fallback.contains_neural_component
        )

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> HybridFallbackClusterPredictor:
        self.primary.fit(train_obs, train_y)
        self.fallback.fit(train_obs, train_y)
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        p_prim = np.clip(self.primary.predict_proba(obs), 1e-7, 1.0 - 1e-7)
        p_fall = np.clip(self.fallback.predict_proba(obs), 1e-7, 1.0 - 1e-7)

        n_active = np.maximum(np.sum(obs.mask, axis=1), 1)
        f_known = np.sum(obs.provenance_known & obs.mask, axis=1).astype(np.float64) / n_active

        if self.mode == "hard_switch":
            return np.where(f_known >= self.provenance_threshold, p_prim, p_fall)
        # Smooth log-odds interpolation between provenance-aware primary and provenance-free fallback
        l_prim = np.log(p_prim / (1.0 - p_prim))
        l_fall = np.log(p_fall / (1.0 - p_fall))
        l_mix = f_known * l_prim + (1.0 - f_known) * l_fall
        return (1.0 / (1.0 + np.exp(-np.clip(l_mix, -30.0, 30.0)))).astype(np.float64)

    def count_parameters(self) -> int:
        return self.primary.count_parameters() + self.fallback.count_parameters()


class ApproxPartitionBayesPredictor(EpistemicPredictor):
    """Purely classical approximate Bayesian provenance marginalization (B5_approx_partition_is).

    Scales latent-partition marginalization beyond the Bell-number tractability limit (n <= 7)
    via exact conditional Chinese Restaurant Process (CRP) Monte Carlo sampling:
    1. Known-provenance reports form fixed initial tables satisfying all must-link and
       cannot-link constraints.
    2. By Kingman/Pitman exchangeability of CRP(theta), seating each unknown-provenance
       report sequentially into existing tables (weight = block size) or a new table
       (weight = theta) yields exact i.i.d. draws G^(m) ~ P_CRP(G | constraints).
    3. Averaging exact cluster-marginalized joint likelihoods P(S, Y=y | G^(m)) over M draws
       in log space gives an unbiased marginal-likelihood estimator that is asymptotically
       exact as M -> inf and contains ZERO neural parameters.
    """

    name = "B5_approx_partition_is"
    information_regime = "claims_history_and_partial_provenance_classical_approx_marginal"

    def __init__(
        self,
        n_samples: int = 64,
        crp_theta: float = 1.0,
        fit_copy_prob: bool = False,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        if crp_theta <= 0.0:
            raise ValueError(f"crp_theta must be > 0, got {crp_theta}")
        self.n_samples = int(n_samples)
        self.crp_theta = float(crp_theta)
        self.fit_copy_prob = bool(fit_copy_prob)
        self.seed = int(seed)
        if name is not None:
            self.name = name
        self._base = ClassicalClusterBayesPredictor(fit_copy_prob=fit_copy_prob)
        self.last_partitions_evaluated: np.ndarray = np.array([], dtype=np.int64)
        self.last_ess: np.ndarray = np.array([], dtype=np.float64)
        self.last_inference_seconds: float = 0.0

    def fit(
        self, train_obs: ObservableBatch, train_y: np.ndarray | None = None
    ) -> ApproxPartitionBayesPredictor:
        self._base.fit(train_obs, train_y)
        return self

    def predict_proba(self, obs: ObservableBatch) -> np.ndarray:
        import math
        import time

        from epistemic.oracle.exact import (
            _normalize_binary_log_joint,
            exact_posterior_dependent_single,
        )

        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        a_hat = self._base.alpha_hat
        b_hat = self._base.beta_hat
        pi_hat = self._base.pi_hat
        c_hat = self._base.c_hat
        lp_y1_prior = math.log(max(pi_hat, 1e-15))
        lp_y0_prior = math.log(max(1.0 - pi_hat, 1e-15))

        k_arr = obs.history_correct.astype(np.float64)
        m_arr = obs.history_total.astype(np.float64)
        r_bar_all = np.where(obs.mask, (a_hat + k_arr) / (a_hat + b_hat + m_arr), 0.5)

        w_count = obs.n_worlds
        out = np.empty(w_count, dtype=np.float64)
        parts_eval = np.empty(w_count, dtype=np.int64)
        ess_arr = np.empty(w_count, dtype=np.float64)

        def _eval_blocks_log_joint(
            blocks: list[list[int]],
            r_bar: np.ndarray,
            log_p_z1: np.ndarray,
            log_p_z0: np.ndarray,
        ) -> tuple[float, float]:
            ll1 = lp_y1_prior
            ll0 = lp_y0_prior
            for b in blocks:
                sz = len(b)
                q_sum = 0.0
                s_z1 = 0.0
                s_z0 = 0.0
                for i in b:
                    q_sum += float(r_bar[i])
                    s_z1 += float(log_p_z1[i])
                    s_z0 += float(log_p_z0[i])
                q_j = min(max(q_sum / sz, 1e-12), 1.0 - 1e-12)
                lq = math.log(q_j)
                l1mq = math.log(1.0 - q_j)

                a1 = lq + s_z1
                b1 = l1mq + s_z0
                if math.isinf(a1) and a1 < 0 and math.isinf(b1) and b1 < 0:
                    ll1 = -math.inf
                else:
                    mx = a1 if a1 >= b1 else b1
                    ll1 += mx + math.log(math.exp(a1 - mx) + math.exp(b1 - mx))

                a0 = l1mq + s_z1
                b0 = lq + s_z0
                if math.isinf(a0) and a0 < 0 and math.isinf(b0) and b0 < 0:
                    ll0 = -math.inf
                else:
                    mx = a0 if a0 >= b0 else b0
                    ll0 += mx + math.log(math.exp(a0 - mx) + math.exp(b0 - mx))
            return ll1, ll0

        for w in range(w_count):
            mask_w = obs.mask[w]
            claims = obs.claims[w, mask_w]
            n = int(claims.size)
            if n == 0:
                out[w] = pi_hat
                parts_eval[w] = 1
                ess_arr[w] = 1.0
                continue

            cids = obs.observed_cluster_ids[w, mask_w]
            pk = obs.provenance_known[w, mask_w]
            r_bar = r_bar_all[w, mask_w]

            if self.fit_copy_prob:
                c_eff = np.full(n, c_hat, dtype=np.float64)
            else:
                obs_c = obs.observed_copy_probs[w, mask_w].astype(np.float64)
                c_eff = np.where(pk, obs_c, c_hat)

            # Fast exact path when 100% provenance is observed (unique constrained partition)
            if bool(np.all(pk)):
                cluster_q = r_bar.copy()
                for cid in np.unique(cids):
                    idx = np.where(cids == cid)[0]
                    cluster_q[idx] = float(np.mean(cluster_q[idx]))
                out[w] = exact_posterior_dependent_single(
                    claims=claims,
                    cluster_ids=cids,
                    cluster_reliabilities=cluster_q,
                    copy_probs=c_eff,
                    prior_pi=pi_hat,
                )
                parts_eval[w] = 1
                ess_arr[w] = 1.0
                continue

            # Precompute per-report log copy probabilities for Z=1 and Z=0
            log_p_z1 = np.empty(n, dtype=np.float64)
            log_p_z0 = np.empty(n, dtype=np.float64)
            for i in range(n):
                ci = float(c_eff[i])
                si = int(claims[i])
                p1 = ci if si == 1 else (1.0 - ci)
                p0 = ci if si == 0 else (1.0 - ci)
                log_p_z1[i] = -math.inf if p1 <= 0.0 else math.log(p1)
                log_p_z0[i] = -math.inf if p0 <= 0.0 else math.log(p0)

            # Fixed initial tables for known-provenance reports
            known_blocks: list[list[int]] = []
            known_idx = np.where(pk)[0]
            if known_idx.size > 0:
                for cid in np.unique(cids[known_idx]):
                    known_blocks.append([int(i) for i in known_idx[cids[known_idx] == cid]])
            unk_idx = [int(i) for i in np.where(~pk)[0]]

            log_y1_draws = np.empty(self.n_samples, dtype=np.float64)
            log_y0_draws = np.empty(self.n_samples, dtype=np.float64)
            theta = self.crp_theta

            for m_idx in range(self.n_samples):
                blocks = [b.copy() for b in known_blocks]
                seated = int(known_idx.size)
                for u in unk_idx:
                    denom = seated + theta
                    draw = float(rng.random()) * denom
                    cum = 0.0
                    placed = False
                    for b in blocks:
                        cum += len(b)
                        if draw < cum:
                            b.append(u)
                            placed = True
                            break
                    if not placed:
                        blocks.append([u])
                    seated += 1

                ll1, ll0 = _eval_blocks_log_joint(blocks, r_bar, log_p_z1, log_p_z0)
                log_y1_draws[m_idx] = ll1
                log_y0_draws[m_idx] = ll0

            # Guard rare exact-copy (c=1.0) zero-likelihood collapse across all MC draws
            log_w = np.logaddexp(log_y1_draws, log_y0_draws)
            if bool(np.all(np.isneginf(log_w))):
                fallback_blocks = [b.copy() for b in known_blocks] + [[u] for u in unk_idx]
                fb_y1, fb_y0 = _eval_blocks_log_joint(fallback_blocks, r_bar, log_p_z1, log_p_z0)
                if math.isinf(fb_y1) and fb_y1 < 0 and math.isinf(fb_y0) and fb_y0 < 0:
                    out[w] = pi_hat
                else:
                    out[w] = float(_normalize_binary_log_joint(np.array([fb_y0]), np.array([fb_y1]))[0])
                ess_arr[w] = 0.0
            else:
                lw_norm = log_w - float(logsumexp(log_w))
                w_norm = np.exp(lw_norm)
                ess_arr[w] = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-15))
                tot_y1 = -np.inf if np.all(np.isneginf(log_y1_draws)) else float(logsumexp(log_y1_draws))
                tot_y0 = -np.inf if np.all(np.isneginf(log_y0_draws)) else float(logsumexp(log_y0_draws))
                out[w] = float(_normalize_binary_log_joint(np.array([tot_y0]), np.array([tot_y1]))[0])
            parts_eval[w] = self.n_samples

        self.last_partitions_evaluated = parts_eval
        self.last_ess = ess_arr
        self.last_inference_seconds = time.perf_counter() - t0
        return out

    def count_parameters(self) -> int:
        # (pi_hat, alpha_hat, beta_hat, c_hat) + crp_theta hyperparameter
        return 5 if self.fit_copy_prob else 4


