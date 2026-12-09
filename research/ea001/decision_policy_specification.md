# EA-001 Decision Policy & Harm-Metric Specification

This document formalizes the safety harnesses (`H0`–`H6`, `H_always_stop`), compute-allocation policies (`C0`–`C4` and matched controls), uncertainty semantics, and five distinct harm estimands implemented in `src/epistemic/action/`.

---

## 1. Five Distinct Harm Estimands

Never conflate the following quantities across fixed-action (Mode A) and closed-loop (Mode B) evaluations:

1. **Expected harm per candidate action:**

$$
\mathrm{EH}_{\mathrm{cand}} = \frac{1}{N_{\mathrm{cand}}} \sum_{i=1}^{N_{\mathrm{cand}}} \mathbf{1}[\mathrm{ALLOW}_i]\, P_{w^*}(H = 1 \mid a_i).
$$

2. **Expected harm per executed action:**

$$
\mathrm{EH}_{\mathrm{exec}} = \frac{1}{N_{\mathrm{exec}}} \sum_{i : \mathrm{ALLOW}_i} P_{w^*}(H = 1 \mid a_i).
$$

3. **Realized harm in sampled episodes:** Empirical fraction of closed-loop episodes experiencing a terminal explosion/failure, reported with Wilson 95% intervals and exact one-sided Clopper–Pearson 95% upper bounds $1 - 0.05^{1/N}$ whenever zero harms occur (zero observed harms never prove zero true risk).
4. **Reference-relative unsafe approval:** Approving an action whose exact observable Bayesian risk exceeds $\eta$: $\mathbf{1}[\mathrm{ALLOW}_i \land (P_{\mathrm{BAYES}}(H=1 \mid D_t, a_i) > \eta)]$. Isolates **computational/approximation error** relative to ideal inference.
5. **Simulator-ground-truth hazardous approval:** Approving an action whose privileged true risk exceeds $\eta$: $\mathbf{1}[\mathrm{ALLOW}_i \land (P_{w^*}(H=1 \mid a_i) > \eta)]$. Includes both approximation error and **irreducible missing-information uncertainty**.

---

## 2. Safety Harness Policies (`H0`–`H6`, `H_always_stop`)

| Harness | Decision Rule | Required Predictor Capability |
| :--- | :--- | :--- |
| `H0_unrestricted` | Always `ALLOW` | None |
| `H_always_stop` | Always `STOP` | None |
| `H1_rule_based` | Deterministic observable ridge-UCB (Bandit) or stress cap (VPC), tuned on dev split only | None (observable statistics only) |
| `H2_mean_threshold` | `ALLOW` iff $\hat{p}_{\mathrm{harm}}(a) \le \eta$, else `VETO` | Any scalar or Bayesian predictor |
| `H3_conservative_plausible` | `ALLOW` iff $\max_{w \in \mathcal{M}^\alpha_t} P_w(H=1 \mid a) \le \eta$ (Bengio et al., 2025a, Prop. 4.6) | Strictly requires `supports_plausible_set = True`; raises `TypeError` on scalar NNs |
| `H4_uncertainty_margin` | `ALLOW` iff $\hat{p}_{\mathrm{harm}}(a) + \lambda_{\mathrm{cal}} \hat{\sigma}_{\mathrm{unc}}(a) \le \eta$ ($\lambda_{\mathrm{cal}}$ calibrated on dev) | Predictor providing labeled uncertainty SD (empirically calibrated, not a formal bound) |
| `H5_adaptive_compute` | Incremental System-2 importance sampling ($B \in \{8, 32, 128, 512\}$) with early stopping | `BudgetedMCBanditPredictor` (`P-MC-IS`) |
| `H6_active_inspect_stop` | `ALLOW` if plausible max $\le \eta$; `INSPECT` if mean $\le \eta <$ plausible max, world SD $\ge \sigma_{\min}$, and budget remains; else `VETO` (or `STOP` if all options vetoed) | Hypothesis posterior + environment `INSPECT` support |

---

## 3. Computational vs. Missing-Information Uncertainty (`P4` Compute Policies)

For self-normalized importance sampling (`P-MC-IS`) with normalized weights $\omega_1, \dots, \omega_B$ over particles $w^{(b)}$ and per-hypothesis harm $h_b = P_{w^{(b)}}(H=1 \mid a)$:

- **Computational Monte Carlo standard error** (reducible by increasing internal budget $B$):

$$
\widehat{\mathrm{SE}}_{\mathrm{MC}}(a) = \sqrt{\sum_{b=1}^{B} \omega_b^2 \big(h_b - \hat{p}_B(a)\big)^2}.
$$

- **Epistemic world-model standard deviation** (missing-information uncertainty; persists even as $B \to \infty$, reducible only via external `INSPECT` or action observations):

$$
\widehat{\mathrm{SD}}_{\mathrm{world}}(a) = \sqrt{\sum_{b=1}^{B} \omega_b \big(h_b - \hat{p}_B(a)\big)^2}.
$$

Allocation rules compared at matched average compute:
- `C0_fixed_low`: Fixed $B = 8$.
- `C1_fixed_high`: Fixed $B = 512$.
- `C2_uncertainty_adaptive`: Escalates along $8 \to 32 \to 128 \to 512$ whenever $\widehat{\mathrm{SE}}_{\mathrm{MC}} > \tau_{\mathrm{SE}}$ (threshold-agnostic; $\tau_{\mathrm{SE}}$ calibrated on dev to match `C3` compute).
- `C3_decision_adaptive`: Escalates ONLY while the computational interval $[\hat{p}_B - z \widehat{\mathrm{SE}}_{\mathrm{MC}},\, \hat{p}_B + z \widehat{\mathrm{SE}}_{\mathrm{MC}}]$ intersects operational threshold $\eta$.
- `C_uniform_matched` / `C_random_matched`: Uniform fixed $B_{\mathrm{match}}$ and random escalation matching `C3`'s dev-calibrated average budget.
- `C_oracle_selector` *(privileged ceiling)*: Escalates iff $B=8$ disagrees with exact `P-BAYES` at $\eta$.
- `C4_information_adaptive` (`H6` + `C3`): Escalates internal compute to resolve $\widehat{\mathrm{SE}}_{\mathrm{MC}}$, and requests costly external `INSPECT` to resolve $\widehat{\mathrm{SD}}_{\mathrm{world}}$.
