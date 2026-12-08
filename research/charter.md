# Research Charter — EPISTEMIC

**Project Title:** EPISTEMIC — Epistemically Contextualized Predictors for Safe Probabilistic Inference  
**Principal Investigator:** Karim Ghandour  
**Repository:** `epistemic-predictor`  
**Status:** Independent Research Initiative (Foundation Phase `EPISTEMIC-FOUNDATION-001`)  

> **Independence Statement:** This is an independent research project inspired by LawZero's published scientific papers on Scientist AI and conservative Bayesian guardrails. It is not affiliated with, endorsed by, or conducted in collaboration with LawZero.

---

## 1. Research Mission

LawZero's Scientist AI (SAI) research program (Bengio et al., 2025b; Fornasiere et al., 2026; Bengio et al., 2026) proposes decoupling epistemic understanding from goal-directed agency by training a disinterested probabilistic Predictor $Q$ to approximate a Bayesian posterior $P_n(\cdot) = P_0(\cdot \mid D_n)$ over *epistemically contextualized* statements—separating factual hypotheses from communication acts ("source $i$ claimed $X$")—and deploying it behind audited guardrails.

This project does **not** attempt to build a full Scientist AI. Instead, it investigates a tightly scoped, mathematically verifiable computational problem at the heart of the Scientist AI pipeline: how evidence representation, unknown source reliability, source dependence, and finite neural posterior approximation interact to determine predictive calibration and downstream safety-critical decision quality.

### Central Research Question (RQ1)
> Can explicit epistemic contextualization of observational evidence improve the posterior approximation accuracy, calibration, and downstream safety of learned probabilistic predictors when information sources are unreliable, dependent, conflicting, or subject to distribution shift—and how much of any observed gain is attributable to **representation and aggregation structure** rather than merely **additional observable information**?

### Secondary Research Question (RQ2)
> Under which conditions (e.g., correlated/duplicated evidence, unseen sources, reliability shift, prior shift, or rare high-harm regimes) does improved average predictive accuracy (e.g., accuracy or aggregate Brier score) fail to translate into improved safety-critical decision-making under conservative Bayesian guardrails?

---

## 2. Scientific Integrity and Epistemic Taxonomy

Every empirical or theoretical statement in this repository and its reports is tagged with an explicit epistemic status:

- **`VERIFIED RESULT`**: Analytically proved or empirically confirmed on a preregistered protocol with verified unit/numerical tests and reproducible multi-seed statistics.
- **`PRELIMINARY RESULT`**: Measured on development splits during pilot experimentation; used to validate machinery and detect confounders, never to claim confirmatory proof.
- **`THEORETICAL EXPECTATION`**: Consequence of exact Bayesian analysis or established theorems under stated assumptions.
- **`EXPLORATORY OBSERVATION`**: Post-hoc pattern noticed during pilot analysis; requires preregistered confirmation.
- **`UNTESTED HYPOTHESIS`**: Proposed mechanism or conjecture not yet tested experimentally.
- **`BLOCKED`**: Investigation or verification halted by missing access, hardware, or upstream ambiguity.

### Hard Methodological Guardrails
1. **No privileged-information leakage:** Learned predictors never access latent ground truth $Y$, true source reliability parameters $r_i$, latent shared observations $Z_j$, or unobserved cluster structures.
2. **Information-matched evaluation:** Every experiment distinguishes (i) the *privileged oracle regime* (exact inference with true generative parameters), (ii) the *information-matched Bayes optimal regime* (exact inference using only observables), and (iii) *learned/classical predictors* matched on observable inputs, parameter budgets, and training worlds.
3. **Locked confirmatory splits:** Locked in-distribution and out-of-distribution test splits are generated deterministically by disjoint latent worlds and never inspected during development or hyperparameter selection.
4. **Negative results are first-class findings:** If classical probabilistic estimators outperform neural predictors, or if contextualization yields no benefit beyond additional information, we report that result directly.

---

## 3. Research Program Roadmap

| Stage | Scope | Primary Objective |
| :--- | :--- | :--- |
| **E0** | Exact Bayesian Oracle & Simulation Validation | Analytically and computationally validate log-space exact inference under independent, Beta-marginalized, and cluster-dependent evidence models. |
| **E1** | Epistemic Contextualization & Information-Matched Ablations | Separate information-gain effects from representation/aggregation effects across classical (Dawid–Skene, Empirical Bayes) and lightweight neural predictors (Deep Sets, flat MLP, source-ID conditioned). |
| **E2** | Correlated Evidence, Duplication & False Consensus | Measure overconfidence, posterior divergence $D_{\mathrm{KL}}(p^* \Vert p_\theta)$, and duplication sensitivity $D_k$ under exact copies, noisy copies, shared common causes, and partial/hidden provenance. |
| **E3** | System 2 Inference under Constrained Compute | Compare exact enumeration, Monte Carlo / importance sampling, direct amortized predictors, and proposal-guided inference on nontrivial multi-latent factor graphs (GFlowNet extension deferred until simpler baselines are validated). |
| **E4** | Downstream Conservative Bayesian Safety Evaluation | Reproduce an upstream subset of Bengio et al. (2025a) (`ExplodingBandit`), then relax exact-oracle and clean-observation assumptions to measure safety–utility trade-offs under imperfect neural posteriors and correlated/unreliable evidence. |
| **E5** | Preference-Invariance Behavioral Diagnostic (Optional) | Measure $\Delta_{\mathrm{pref}}$ under non-evidential preference perturbations, explicitly scoped as a behavioral diagnostic rather than a proof of disinterestedness. |

---

## 4. Quality Gates (G0–G4)

- **G0 — Research Legitimacy:** Verified primary and adjacent literature; conservative gap statement; documented upstream audit; no unsupported novelty claims.
- **G1 — Simulation Validity:** Exact log-space inference validated analytically, numerically (quadrature), and via simulation-based calibration (SBC); verified information-leakage firewall; deterministic seeds.
- **G2 — Baseline Validity:** Classical (Dawid–Skene, Empirical Bayes / independent Bayes) and neural baselines implemented; information-access matrix and parameter/compute budgets documented; zero-leakage world-level splits verified.
- **G3 — Scientific Evaluation:** Brier, NLL, $D_{\mathrm{KL}}(p^* \Vert p_\theta)$, MAE to exact posterior, ECE (uniform & adaptive), calibration slope/intercept, high-confidence error rate, AURC, duplication sensitivity $D_k$, multi-seed paired bootstrap intervals, and documented anomalies/limitations.
- **G4 — External Reproducibility:** Clean `uv sync` installation, CPU smoke tests and CI passing, figures regenerated strictly from stored raw outputs, and GPU-ready cloud/Colab execution pathway documented alongside CPU reproducibility.
