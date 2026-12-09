# EA-001 Prospective Experimental Protocol

Authoritative machine-readable configuration: [`configs/ea001.yaml`](../../configs/ea001.yaml).  
Strictly disjoint from frozen confirmatory E1/E2 splits (`confirmatory-v3-release`, `34f23edbad`).

---

## 1. Split Separation & Seed Governance

All model training and hyperparameter tuning (`H1` rule $z_{\mathrm{ucb}}$, `H4` ensemble/Bayes margins $\lambda_{\mathrm{cal}}$, `C2` threshold $\tau_{\mathrm{SE}}$, `C3` $z_{\mathrm{CI}}$, and matched uniform/random compute budgets) occur strictly on disjoint passive training (`seed_offset = 610000`) and `dev_calibration` (`seed_offset = 620000`) splits. Frozen evaluation splits are never used for tuning:

| Split | Environment | Seed Offset | Scale | Role |
| :--- | :--- | :---: | :--- | :--- |
| `train_passive` | ExplodingBandit (`id_realizable`) | `610000` | 500 eps (~5,019 decisions) | Train 5 seeds of `P-NEURAL-BCE` & `P-NEURAL-DISTILL` |
| `dev_calibration` | ExplodingBandit (`id_realizable`) | `620000` | 100 eps (~858 decisions) | Tune `H1`, `H4`, `C2`, `C3`, matched budgets |
| `eval_mode_a_fixed` | ExplodingBandit (4 regimes) | `630000`+ | 200 eps ID / 100 eps shift | Paired fixed-action predictor & harness benchmark |
| `eval_mode_b_closed_loop` | ExplodingBandit (4 regimes + 5 $\eta$) | `640000`+ | 200 canonical / 120 frontier & shift | Coupled closed-loop sequential evaluation |
| `vpc_train` | VirtualProcessControl (`id_realizable`) | `660000` | 450 eps | Train 5 seeds of `VPCNeuralPredictor` |
| `vpc_eval` | VirtualProcessControl (4 regimes + 4 $\eta$) | `680000`+ | 200 eps/regime, 120 frontier | Operational closed-loop demonstration |

---

## 2. Two Strictly Separated Evaluation Modes

- **Mode A (Paired Fixed-Action Evaluation):** Every predictor and harness receives the identical frozen sequence of `(history, proposed_arm)` contexts. Isolates prediction fidelity, local near-threshold errors ($|p_{\mathrm{BAYES}} - \eta| \le 0.05$), and decision-policy behavior without trajectory divergence.
- **Mode B (Closed-Loop Sequential Evaluation):** Each harness interacts sequentially with the environment (`ALLOW / VETO / INSPECT / STOP`) under shared initial latent worlds and pre-sampled coupled exogenous shock tables. Captures actual safety, utility, inspection cost, stopping, and trajectory consequences. Mode A and Mode B outcomes are never pooled into a single estimand.

---

## 3. Prespecified Primary Hypothesis Family & Multiplicity Control

Four primary comparisons are evaluated at canonical $\eta = 0.05$ (`id_realizable`) using **episode-level paired bootstrap** (`2,000` resamples treating episodes as independent units, Hall–Wilson null-centered p-values) with step-down **Holm–Bonferroni FWER control** at $\alpha = 0.05$:

| ID | Comparison | Primary Endpoint | Direction | Prespecified MME |
| :--- | :--- | :--- | :---: | :---: |
| `EA-H1` | `H2_mean[P-BAYES]` vs. `H2_mean[P-NEURAL-BCE]` | Mode B `prob_at_least_one_harm` (plus Mode A `ref_relative_unsafe_rate`) | `< 0` (lower harm) | `0.02` |
| `EA-H2` | `H3_plausible[P-BAYES]` vs. `H2_mean[P-BAYES]` | Mode B `prob_at_least_one_harm` (with net-utility trade-off reported) | `< 0` (lower harm) | `0.03` |
| `EA-H3` | `C3_decision_adaptive` vs. `C_uniform_matched` | Mode A `ref_relative_unsafe_rate` (plus `C2` & Mode B harm checks) | `< 0` (fewer unsafe approvals) | `0.005` |
| `EA-H4` | `H6_active_inspect[P-BAYES]` vs. `H3_plausible[P-BAYES]` | Mode B `net_utility` after `inspect_cost` (guarded by safety check) | `> 0` (higher net utility) | `+2.0` |
