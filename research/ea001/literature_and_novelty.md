# EA-001 Scientific Literature Grounding & Novelty Discipline

Every citation below is verified against primary bibliographic records (PMLR, arXiv, Wiley/DOI, LawZero, and peer-reviewed ML/decision-theory proceedings). This document delineates what EA-001 **replicates**, what is **engineering prototyping**, and what constitutes **empirical scientific characterization**.

---

## 1. Core Scientist AI & Conservative Oversight Literature

1. **Bengio, Y., Cohen, M. K., Malkin, N., MacDermott, M., Fornasiere, D., Greiner, P., & Kaddar, Y. (2025a).** *Can a Bayesian Oracle Prevent Harm from an Agent?* UAI 2025, PMLR 286:257–270 (`arXiv:2408.05284`).
   - *Formal result:* Under realizability ($w^* \in \mathcal{M}$, $P_0(w^*) > 0$) and exact Bayesian posterior updates, the inverse posterior $W_t = P(w^* \mid D_t)^{-1}$ is a supermartingale; Ville's maximal inequality yields simultaneous trajectory-level harm overestimation via the Proposition 4.6 plausible set $\mathcal{M}^\alpha_t$.
   - *EA-001 relation:* Clean-room baseline (`H3_plausible[P-BAYES]`) in `ExplodingBanditActionEnv` and `VirtualProcessControlEnv`, explicitly relaxed to finite-budget importance sampling (`P-MC-IS`), scalar neural predictors (`P-NEURAL`), and misspecified regimes where supermartingale guarantees no longer hold.
2. **Bengio, Y., Richardson, O., et al. (2026).** *Safety from Honesty in a Disinterested AI Predictor.* `arXiv:2606.29657v2` (Jun–Jul 2026).
   - *Formal result:* Separates ideal contextualized posterior $P_n$ from learned predictor $Q$; establishes asymptotic convergence (Sec. 4, Props. 4.14 & 4.16), threshold-margin reasoning (Claim 4.18), and training-time safety bounds under consequence invariance (Thm. 5.26).
   - *EA-001 relation:* Empirically examines the finite-compute, finite-sample gap $Q_\theta \neq P_n$ when predictions drive binary safety interventions (`ALLOW / VETO / INSPECT / STOP`). We do **not** claim that training on passive outcome labels alone proves consequence invariance or Theorem 5.26.
3. **Fornasiere, D., Richardson, O., Gendron, G., Serban, I., & Bengio, Y. (2026).** *The Scientist AI: Safe by Design, by Not Desiring.* LawZero publication (Feb/May 2026).
   - *Contribution:* Defines agency pillars (affordances, goal-directedness, intelligence), disinterested prediction, and separation between creative/action proposers and neutral probability estimators.
4. **Bengio, Y. (2026).** *Extended Generalization and Improved Safety with the System-2 Features of the Scientist AI.* AI Magazine, 47(4), `doi:10.1002/aaai.70117` (Oct 2026; verified abstract and DOI metadata only due to publisher paywall).
   - *Contribution:* Argues that spending inference-time System-2 compute on query-specific latent marginalization reduces computational uncertainty relative to fast System-1 direct predictors.

---

## 2. Adjacent Decision Theory, Safe Exploration & Adaptive Compute

- **Value of Information (VoI):** Howard (1966), *Information Value Theory*, IEEE TSSC 2(1):22–26. Distinguishes internal computational refinement (free of world interaction) from costly external sensing that resolves missing world-state information—directly motivating EA-001's separation of $\widehat{\mathrm{SE}}_{\mathrm{MC}}$ (`C3`) from $\widehat{\mathrm{SD}}_{\mathrm{world}}$ (`C4` / `INSPECT`).
- **Safe Exploration & Bayesian Risk Constraints:** Moldovan & Abbeel (2012, ICML, *Safe Exploration in Markov Decision Processes*); Sui, Gotovos, Burdick, & Krause (2015, ICML, *SafeOpt*); Garcelon et al. (2020, AISTATS, *Conservative Exploration in Bandits*). Establishes that risk-neutral expected-risk rules systematically under-protect early episodes compared to plausible-set or UCB-constrained policies.
- **Selective Prediction & Risk–Coverage:** Geifman & El-Yaniv (2017, NeurIPS 30); Gneiting & Raftery (2007, JASA). Motivates abstention (`VETO`/`STOP`) and proper scoring vs. threshold-crossing diagnostics.
- **Adaptive Inference-Time Computation:** Graves (2016, `arXiv:1603.08983`, *Adaptive Computation Time*); Snell, Lee, Xu, & Kumar (2024, `arXiv:2408.03314`, *Scaling LLM Test-Time Compute Optimally*). Shows compute scaling depends on query difficulty; EA-001 tests whether **decision-threshold proximity** (`C3`) outperforms both uniform allocation and threshold-agnostic uncertainty allocation (`C2`) at matched compute budgets.

---

## 3. Explicit Attribution: Replication vs. Engineering vs. Contribution

| Element in EA-001 | Classification | Justification |
| :--- | :--- | :--- |
| Clean-room `ExplodingBandit` + Prop. 4.6 plausible set (`H3`) | **Clean-room replication** | Reproduces Bengio et al. (2025a) equations and analytical invariants without vendoring upstream code. |
| Modular 5-component harness + `VirtualProcessControl` + Interactive Sandbox | **Research engineering prototype** | Transparent, inspectable testbed making prediction vs. intervention vs. stopping dynamics observable in real time. |
| Crossed predictor $\times$ harness attribution, matched-budget `C3` vs. `C2`/uniform compute study, and internal compute (`mc_se`) vs. external `INSPECT` (`epistemic_std`) trade-off | **Empirical scientific characterization** | Quantifies where approximation error, intervention conservativeness, adaptive System-2 compute, and active observation each succeed or fail (including negative results). |
