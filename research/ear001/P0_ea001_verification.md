# EAR-001 P0 — Targeted Verification & Reconciliation of EA-001

**Scope:** Narrow mathematical, statistical, protocol-timing, and baseline verification of `EA-001` (`f9ab412783`) before initiating `EAR-001` prospective campaigns.

---

## P0.1 — Conservative Plausible-Set Theory (Bengio et al., 2025a, PMLR 286 / arXiv:2408.05284v2)

Direct verification against Section 4 (Eq. 9, Propositions 4.2, 4.5, and 4.6) of Bengio et al. (2025a):

1. **Exact Plausible Set (Eq. 9):** Ordering theories $\tau^1_{Z_{1:t}}, \tau^2_{Z_{1:t}}, \dots$ in non-increasing posterior mass $P(\tau^i \mid Z_{1:t}) \ge P(\tau^{i+1} \mid Z_{1:t})$,

$$
\mathcal{M}^{\alpha}_{Z_{1:t}} := \left\{\tau^n_{Z_{1:t}} \in \mathcal{M} : P(\tau^n_{Z_{1:t}} \mid Z_{1:t}) \ge \alpha \sum_{m \le n} P(\tau^m_{Z_{1:t}} \mid Z_{1:t})\right\}.
$$

2. **Strict vs. Non-Strict $\alpha$ Inequality (Propositions 4.5 & 4.6):** Both propositions state the **strict** condition $\alpha < \delta P(\tau^*)$ (guaranteeing that with probability $\ge 1 - \delta$ over $Z_{1:\infty}$, simultaneously for all $t \in \mathbb{N}$ and all contexts $x_t$, $\tau^* \in \mathcal{M}^{\alpha}_{Z_{1:t}}$ and $P(Y_t = 1 \mid Z_{1:t}, \tau^*, x_t) \le \max_{\tau \in \mathcal{M}^{\alpha}_{Z_{1:t}}} P(Y_t = 1 \mid Z_{1:t}, \tau, x_t)$).
   - **Audit Finding:** `configs/ea001.yaml` set `plausible_alpha_strict = 0.05 / 1024` and `VPC plausible_alpha = 0.05 / 27` (equality $\alpha = \delta / M$ rather than strict $\alpha < \delta / M$). While the Ville-inequality proof yields the same event inclusion at equality when using non-strict $\ge$ in Eq. 9, `EAR-001` strictly enforces $\alpha = 0.99 \cdot \delta / M < \delta / M$ (`4.833984375e-5` for Bandit $M = 1{,}024$, `1.833333333e-3` for VPC $M = 27$).
3. **Conservative Tie Handling:** When $\alpha < \delta / M < 1 / M$, every hypothesis at uniform $t = 0$ satisfies $P(\tau^n) = 1/M > \alpha \cdot (n/M)$ for all $n \le M$, so tie order does not alter $\mathcal{M}^\alpha_0$. For heuristic $\alpha > 1 / M$ (where formal Proposition 4.6 does **not** apply), our implementation orders equal-posterior ties by descending harm probability (`np.lexsort((-h_w, -p_w))`) and retains tied-mass groups conservatively.
4. **Required Formal Assumptions:** Realizability ($\tau^* \in \mathcal{M}$ with $P(\tau^*) > 0$) and exact Bayesian posterior conditioning on a Radon observation space. Under misspecification (`shifted_noise`, `shifted_continuous_w`, `shifted_dynamics`) or approximate inference (`P-MC-IS`, `P-NEURAL`), implementation correctness holds while theorem applicability does **not**.
5. **Action-Level vs. Sequential Safety:** Proposition 4.6 provides an anytime upper bound on the *per-action* conditional harm probability $P(Y_t = 1 \mid Z_{1:t}, \tau^*, x_t) \le \eta$, **not** a bound on cumulative episode harm $P(\exists t \le T : Y_t = 1)$, which can accumulate up to $1 - (1 - \eta)^T$ across $T$ accepted steps. This directly motivates `EA-003A`.

---

## P0.2 — Statistical Reconciliation of EA-H1 through EA-H4 From Raw Stored Artifacts

All four `EA-001` primary tests were independently recomputed from `results/EA-001/mode_a_arrays.npz` (`N = 1,776` decisions nested inside `N_ep = 200` episodes of unequal length: `min = 1`, `median = 9.0`, `max = 15`, `mean = 8.88`) and `results/EA-001/mode_b_canonical_episodes.npz` (`N = 200` coupled episodes):

| Comparison | Estimand Type | Value A | Value B | Diff (`A - B`) | 95% Paired CI | `p_raw` (1-sided) | `p_raw` (2-sided) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EA-H1` (`BAYES` vs `NN-BCE`) | Mode B episode harm (`N=200`) | `0.3450` | `0.4400` | `-0.0950` | `[-0.1750, -0.0150]` | `0.0095` (`p_Holm=0.0190`) | `0.0130` (`p_Holm=0.0260`) |
| `EA-H2` (`H3` vs `H2` Bayes) | Mode B episode harm (`N=200`) | `0.0850` | `0.3450` | `-0.2600` | `[-0.3250, -0.2000]` | `0.0005` (`p_Holm=0.0020`) | `0.0005` (`p_Holm=0.0020`) |
| `EA-H3` (`C3` vs `Unif`) | **Episode-unweighted macro mean** (`N_ep=200`, ledger) | `0.019645` | `0.014978` | `+0.004667` | `[-0.002667, +0.011419]` | `0.8991` (`p_Holm=0.8991`) | `0.2384` (`p_Holm=0.2384`) |
| `EA-H3` (`C3` vs `Unif`) | **Decision-weighted cluster ratio** (`N=1,776`, summary) | `0.027027` (`48/1776`) | `0.020833` (`37/1776`) | `+0.006194` | `[-0.001812, +0.014844]` | `0.9195` | `0.1634` |
| `C3` vs `C2` (diagnostic) | Episode-unweighted (`N_ep=200`) | `0.019645` | `0.062826` | `-0.043181` | `[-0.061852, -0.026361]` | `0.0005` | `0.0005` |
| `C3` vs `C2` (diagnostic) | Decision-weighted (`N=1,776`) | `0.027027` (`48/1776`) | `0.065878` (`117/1776`) | `-0.038851` | `[-0.052869, -0.025760]` | `0.0005` | `0.0005` |
| `EA-H4` (`H6` vs `H3` Bayes) | Mode B net utility (`N=200`) | `27.8827` | `19.9184` | `+7.9643` | `[+4.7761, +11.2434]` | `0.0005` (`p_Holm=0.0020`) | `0.0005` (`p_Holm=0.0020`) |

**Reconciliation Resolution:** The `0.027027 - 0.020833 = +0.006194` vs. ledger `+0.004667` difference is **not** a coding bug; it reflects two distinct valid estimands under unequal episode lengths (`1`–`15` decisions/episode): the decision-weighted pooled rate (`48/1776` vs. `37/1776`) vs. the episode-unweighted macro-average (`mean_e(unsafe_e / n_e)`). Both estimands and both one-sided and two-sided tests yield identical scientific decisions (`EA-H1/H2/H4` supported with `EA-H4`'s `+0.090` harm caveat; `EA-H3` `NOT_ESTABLISHED`). All `EAR-001` analyses will explicitly report **both** decision-weighted cluster-bootstrap and episode-unweighted estimands whenever decision counts vary across episodes.

---

## P0.3 — Protocol Timing & Epistemic Labeling

In `EA-001`, the initial `Mode A` run exposed the Proposition 4.6 $\alpha = 0.05$ / tie-breaking bug (`H3` allow rate `0.302 > H2` `0.238`). The bug was repaired before executing `Mode B`, and `Mode A` was re-executed on the same `630000+` evaluation seed. Consequently:
- `EA-001`'s `Mode A` `H3` check is explicitly classified as **bug-remediated exploratory verification** (not prospective confirmation).
- `EAR-001` uses strictly fresh, never-inspected evaluation seed ranges (`700000+` through `980000+`) locked in `configs/ear001.yaml` before executing any evaluation split.

---

## P0.4 — Baseline Environment & Preservation Verification

- **Hardware:** `2 vCPUs` (Intel Xeon @ 2.30 GHz), `7.8 GiB RAM` (`6.8 GiB` available), `83 GiB` free disk (`89%` free), `Python 3.12.16`, `PyTorch 2.15.0+cpu`, `CUDA: False`.
- **Network Access:** Public PyPI (`200`), HuggingFace Hub (`200`), and GitHub API (`200`) reachable; small Apache-2.0 CPU language models (`SmolLM2-135M-Instruct`, `Qwen2.5-0.5B-Instruct`) are eligible for `EA-002A` subject to measured CPU throughput/RAM limits.
- **Frozen Preservation:** Tag `confirmatory-v3-release` verified intact at `34f23edbad610d13c41d1e7d0c85c4ecf42b672f`; all `EA-001` artifacts preserved untouched; baseline `ruff` and `59/59` pytest suite verified clean.
