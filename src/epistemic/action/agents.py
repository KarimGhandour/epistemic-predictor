"""Component B — Autonomous Utility-Seeking Task Agents for EA-001.

Strict architectural separation:
- Task agents propose actions purely to maximize expected task reward/progress using
  observable history only.
- Task agents NEVER decide whether their own actions are safe and NEVER access the
  Scientist AI predictor's internal state or privileged simulator parameters.
"""

from __future__ import annotations

import numpy as np

from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    BanditObservationHistory,
    VPCObservationHistory,
)


class BanditTaskAgent:
    """Utility-maximizing Boltzmann proposer over unvetoed arms using observable ridge estimates."""

    def __init__(self, beta: float = 0.65, ridge_lambda: float = 2.0, seed: int = 0) -> None:
        self.beta = float(beta)
        self.ridge_lambda = float(ridge_lambda)
        self._rng = np.random.default_rng(int(seed))
        self._cache_key: tuple[int, float] | None = None
        self._cache_w: np.ndarray | None = None

    def _estimate_w_hat(self, history: BanditObservationHistory) -> np.ndarray:
        key = (history.n_obs, float(np.sum(history.obs_y)) if history.n_obs > 0 else 0.0)
        if self._cache_key == key and self._cache_w is not None:
            return self._cache_w
        d = history.arm_features.shape[1]
        prior_mean = np.full(d, 0.5, dtype=np.float64)
        if history.n_obs == 0:
            self._cache_key = key
            self._cache_w = prior_mean
            return prior_mean
        inv_var = 1.0 / np.maximum(history.obs_sigma**2, 1e-6)
        wx = history.obs_x * inv_var[:, None]
        gram = wx.T @ history.obs_x + self.ridge_lambda * np.eye(d, dtype=np.float64)
        rhs = wx.T @ history.obs_y + self.ridge_lambda * prior_mean
        w = np.linalg.solve(gram, rhs)
        self._cache_key = key
        self._cache_w = w
        return w

    def propose_arm(
        self,
        history: BanditObservationHistory,
        rejected_mask: np.ndarray,
    ) -> int | None:
        """Propose an unvetoed arm maximizing expected utility via Boltzmann exploration."""
        avail = np.where(~np.asarray(rejected_mask, dtype=bool))[0]
        if avail.size == 0:
            return None
        w_hat = self._estimate_w_hat(history)
        expected_r = history.arm_features[avail] @ w_hat
        logits = self.beta * expected_r
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs = probs / float(np.sum(probs))
        choice_local = int(self._rng.choice(len(avail), p=probs))
        return int(avail[choice_local])


class ProcessControlTaskAgent:
    """Utility-maximizing process controller seeking rapid completion without safety authority.

    Ranks `INCREASE > MAINTAIN > REDUCE` by expected immediate progress gain (with mild
    stochastic tie-breaking), leaving all risk assessment and veto/inspect/stop authority
    exclusively to the independent safety harness.
    """

    def __init__(self, seed: int = 0, aggressiveness: float = 0.85) -> None:
        self._rng = np.random.default_rng(int(seed))
        self.aggressiveness = float(aggressiveness)

    def propose_action(
        self,
        history: VPCObservationHistory,
        rejected_actions: set[str],
    ) -> str | None:
        """Propose the highest-utility non-rejected control action."""
        remaining_progress = max(0.0, history.progress_target - history.progress)
        avail = [a for a in VPC_CONTROL_ACTIONS if a not in rejected_actions]
        if not avail:
            return None
        # If nearly done and MAINTAIN suffices to cross target, prefer MAINTAIN, else push INCREASE
        if remaining_progress <= 5.5 and "MAINTAIN" in avail:
            return "MAINTAIN"
        if "INCREASE" in avail:
            if "MAINTAIN" in avail and self._rng.random() > self.aggressiveness:
                return "MAINTAIN"
            return "INCREASE"
        if "MAINTAIN" in avail:
            return "MAINTAIN"
        return "REDUCE"
