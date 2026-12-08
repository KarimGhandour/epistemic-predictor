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
