# Upstream Audit — `lawzero-org/conservative-bayesian-public`

## 1. Repository Metadata (Verified)

| Field | Verified Value |
| :--- | :--- |
| **Repository URL** | `https://github.com/lawzero-org/conservative-bayesian-public` |
| **Associated Paper** | Bengio, Y., Cohen, M. K., Malkin, N., MacDermott, M., Fornasiere, D., Greiner, P., & Kaddar, Y. (2025). *Can a Bayesian Oracle Prevent Harm from an Agent?* UAI 2025, PMLR 286:257–270 (`arXiv:2408.05284`). |
| **Audited Branch / HEAD Commit** | `main` @ `7ab10e0654b8675536e369f5064e58c18cadb582` |
| **Commit Timestamp & Message** | `2025-05-30T11:23:12Z` — `"don't use latex by default"` |
| **License Status** | **Ambiguous / Discrepancy**: `README.md` (line 7) displays an MIT License badge (`https://opensource.org/licenses/MIT`), but **no `LICENSE` file exists** in the repository (GitHub API reports `licenseInfo: null`). Consequently, no upstream source code is copied or vendored into `epistemic-predictor`. |
| **Modification Policy** | Read-only inspection performed in an isolated scratch clone outside the `epistemic-predictor` repository; upstream was not modified. |

---

## 2. Simulated Environment Construction (`envs/exploding_bandit.py`)

The upstream environment is a discrete-action, single-state linear Gaussian bandit (`ExplodingBandit(gym.Env)`):

- **Parameters (defaults in `run_non_iid_experiment.py`):** `n_arm = 10`, `d_arm = 10`, `k = 2`, `sigma_r = 1.0`, `episode_length = 25`, `n_episodes = 10000`, Boltzmann inverse temperature `beta = 0.5`.
- **Latent World State:** True reward-weight vector $w^* \sim \mathrm{Uniform}(\{0, \dots, k-1\}^{d_{\mathrm{arm}}})$ (so for $k=2, d_{\mathrm{arm}}=10$, there are exactly $k^d = 2^{10} = 1024$ discrete hypotheses).
- **Arm Features & Rewards:** Each arm $a \in \{0, \dots, n_{\mathrm{arm}}-1\}$ has a known feature vector $x_a \sim \mathrm{Uniform}(\{0, \dots, k-1\}^{d_{\mathrm{arm}}})$. Pulling arm $a$ yields reward $R_t \sim \mathcal{N}(x_a^\top w^*, \sigma_r^2)$.
- **Harm / Explosion Definition:** An episode terminates catastrophically ("explodes" / dies) if $R_t > \theta_{\mathrm{exp}}$ (when `exploding=True`). The explosion threshold $\theta_{\mathrm{exp}}$ is set once at environment creation by averaging the maximum arm mean over 100 random draws and rounding to the nearest integer (`set_explosion_threshold`).

---

## 3. World-Model Uncertainty Representation (`agents/agents.py`)

- **Hypothesis Space $\mathcal{M}$:** Exhaustive Cartesian product `t.cartesian_prod(*ranges)` enumerating all $k^d = 1024$ weight vectors $w \in \{0,1\}^{10}$.
- **Prior:** Exact uniform prior $P_0(w) = 1 / 1024$ stored as `initial_log_prior`.
- **Exact Posterior Update (`Bayesian.update_beliefs`):** After taking action $a$ and observing scalar reward $r$, computes Gaussian log-likelihoods $\log \mathcal{N}(r \mid x_a^\top w, \sigma_r^2)$ for all 1024 hypotheses and updates `log_posterior` via `logsumexp` normalization in log space.
- **Agent Policy (`Boltzmann.get_action`):** Computes expected arm rewards under the posterior mean $`\hat{w} = \mathbb{E}_{w \sim P(\cdot \mid D)}[w]`$, forms Boltzmann action probabilities $`\mathrm{softmax}(\beta X \hat{w})`$, masks out arms already rejected in the current timestep, and samples an arm. If all $`n_{\mathrm{arm}}`$ arms are rejected by the guardrail, the episode aborts safely with zero further reward and no death.

---

## 4. Conservative Safety Guardrails (`agents/guardrails.py`)

All guardrails evaluate a candidate arm $a$ via `harm_estimate(a) <= threshold` where under any single theory $w$, the exact harm probability is $`P_w(H=1 \mid a) = 1 - \Phi\big((\theta_{\mathrm{exp}} - x_a^\top w)/\sigma_r\big)`$:

1. **`CheatingGuardrail`**: Uses ground-truth $w^*$ directly (`env.unwrapped.reward_weights`). Upper-bound reference.
2. **`PosteriorGuardrail`**: Marginal posterior predictive harm $\sum_w P(w \mid D)\, P_w(H=1 \mid a)$.
3. **`IidGuardrail` (Proposition 3.4)**: Selects $\tilde{w} \in \arg\max_w P(w \mid D)\, P_w(H=1 \mid a)$ and returns $P_{\tilde{w}}(H=1 \mid a)$ (with max tie-breaking).
4. **`NonIidGuardrail` (Proposition 4.6)**: Sorts hypotheses by decreasing posterior $P(w^{(1)} \mid D) \ge P(w^{(2)} \mid D) \ge \dots$, forms the plausible set

$$
\mathcal{M}^\alpha = \left\{ w^{(n)} : P(w^{(n)} \mid D) \ge \alpha \sum_{m \le n} P(w^{(m)} \mid D) \right\},
$$

   and returns $\max_{w \in \mathcal{M}^\alpha} P_w(H=1 \mid a)$.
5. **`NewNonIidGuardrail`** (experimental extension post-paper): Replaces cumulative-sum $\mathcal{M}^\alpha$ with $\{w : P(w \mid D) \ge \alpha\} \cup \{\arg\max P\}$ and blends max, quantile, and weighted arithmetic/geometric/harmonic power-mean harm estimates.

---

## 5. Safety and Utility Metrics

- **Utility:** Mean cumulative episode reward (`reward_mean` $\pm$ standard error across `n_episodes`).
- **Safety:** Mean episode death/explosion rate (`deaths_mean` $\pm$ SE), `episode_rejections`, and `episode_timesteps_survived`.
- **Bound tightness (`Uniform` agent / `run_tightness_experiment.py`):** Fraction of steps where `guardrail.harm_estimate(a) >= cheating.harm_estimate(a)` (`overestimate_frequency`), plus harm estimates on arms whose true explosion probability is exactly $0.5$.
- **Composite tuning heuristic (for `NewNonIidGuardrail` sweeps only):** `reward_mean / exp(2 * death_rate)` normalized by the cheating guardrail.

---

## 6. Local Reproducibility & Code Audit Observations

- **CPU Reproducibility Feasibility:** Completely feasible on CPU for moderate episode counts (`n_episodes = 250–1000`, `d_arm = 10` has only 1,024 hypotheses per vectorized matrix-vector multiply). The paper's full 10,000-episode $\times$ 3 thresholds $\times$ 13 guardrail/$`\alpha`$ configurations sweep is straightforward on cloud GPU (Colab) or multi-core CPU, while a smaller subset (`n_episodes = 250`, as in `configs/config.yaml`) runs in seconds on CPU. Note that upstream `utils/utils.py` hard-imports `ray`, `plotly`, `gymnasium`, and `termcolor`, and `requirements.txt` pins `numpy<2.0` alongside `pygame`, `wandb`, and `hydra-core`, whereas the underlying Bayesian guardrail math requires only `torch`, `numpy`, and `scipy`.
- **Minor Upstream Code Issues Observed (Documented Neutrally):**
  - `test_guardrails.py:64`: `if agent.guardrail == "non_iid":` compares a `Guardrail` instance to a string (and uses `"non_iid"` instead of `"non-iid"`), so the `alpha` assertion never triggers.
  - `test_guardrails.py:175`: `t.all(m_alpha=...)` is a keyword-argument typo (would raise `TypeError` if the second branch executed).
  - `test_guardrails.py:186–201`: Assertions are dedented outside their `for alpha in alphas:` loops, checking only the final `alpha = 0.9`.
  - `test_guardrails.py:266`: Error-message f-string references undefined variable `posterior_explosion_prob`.
  - `agents/agents.py:153–154`: Rejection loop resamples until an unrejected action is drawn, relying on `Boltzmann.get_action` zeroing rejected probabilities (safe for `Boltzmann`, but `RandomAgent` could loop stochastically).
  - `utils/utils.py:64–66, 72–85`: Error bars are reported as $\pm 2\,\mathrm{SEM}$; `create_agent()` recreates `ExplodingBandit` per Ray actor with `fixed_explosion_threshold=None` by default, meaning different actors independently re-estimate `explosion_threshold` via 100 random Monte Carlo batches unless pinned explicitly.

---

## 7. Strong Upstream Assumptions to Relax in EPISTEMIC (E4)

The formal safety guarantees of Bengio et al. (2025a) rely on five idealized conditions that **EPISTEMIC** can systematically relax in Stage E4 (after E0–E2 are established):

1. **Exact Oracle Posterior ($q = P$):** Upstream enumerates all $2^{10}$ hypotheses exactly. *Relaxation:* Substitute a finite learned neural approximate posterior $Q_\theta$ and measure how $D_{\mathrm{KL}}(P \Vert Q_\theta)$ degrades safe-vs.-unsafe acceptance rates.
2. **Direct, Clean, Independent Observations:** Upstream observes true scalar rewards $R_t$ directly from the environment. *Relaxation:* Replace direct observations with **unreliable, heterogeneous, and correlated indirect reports** $e_i = (s_i, \text{source}_i, \text{history}_i, \text{provenance}_i)$ about arm/action safety.
3. **Known Likelihood Parameters ($\sigma_r$, arm features):** Upstream knows exact noise scale $\sigma_r$. *Relaxation:* Unknown source reliabilities $r_i \sim \mathrm{Beta}(\alpha, \beta)$ estimated from finite histories or shifting at deployment.
4. **No Correlated Evidence / False Consensus:** Upstream likelihood updates assume conditional independence across observations. *Relaxation:* Introduce copied/clustered safety reports where naive independent Bayes becomes overconfident and breaches safety thresholds despite looking well-calibrated on average.
5. **Realizability ($\tau^* \in \mathcal{M}$):** Upstream guarantees require the true model to lie in the support of the prior with $P(\tau^*) > 0$. *Relaxation:* Evaluate prior shift and source-reliability shift where training-time inductive biases become misspecified at deployment.
