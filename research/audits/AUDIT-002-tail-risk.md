# AUDIT-002 — Tail-Risk Characterization, Theoretical Safety Bridge, and Mitigation Baselines

> **Audit Scope:** Phase P4 internal methodological audit (`E2-TAIL-RISK-003` and `E2-MITIGATION-001`, development splits only; `PRELIMINARY RESULT`). All ratios are reported alongside exact numerators, denominators, Wilson 95% confidence intervals, and matched-coverage controls.

---

## 1. Re-Auditing the `FOUNDATION-001` "Six-Fold Tail Error Ratio" (`PRELIMINARY RESULT`)

In `FOUNDATION-001`, under OOD noisy copying ($c = 0.80, k = 16$, $N = 500$ worlds), `M2_cluster_aware` achieved small posterior divergence (`KL = 0.0374` nats) yet exhibited `HCER@0.90 = 9.00%` versus the exact oracle's `1.43%` (a ~6.3× ratio).

Re-auditing this regime on **both** the exact `N = 500` foundation sample and a **4× larger sample (`N = 2,000` worlds)** with exact denominators and Wilson 95% intervals reveals a crucial methodological correction:

| Model | Condition | Brier | KL to `O2` | Coverage $C_{0.90}$ | Confident Errors / Preds | Conditional HCER $R_{0.90}$ [95% Wilson CI] | Unconditional Freq $e/N$ [95% CI] | Matched-Cov Risk $R(c=0.40)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `O2_single_world` | `noisy_k16` ($N=500$) | 0.1573 | 0.0000 | 0.140 | `1 / 70` | `0.0143` `[0.003, 0.077]` | `0.0020` `[0.000, 0.011]` | `0.1050` |
| `M2_cluster_aware` (s0) | `noisy_k16` ($N=500$) | 0.1655 | 0.0344 | 0.306 | `15 / 153` | `0.0980` `[0.060, 0.155]` | `0.0300` `[0.018, 0.049]` | `0.1150` |
| `O2_single_world` | `noisy_k16` ($N=2000$) | 0.1777 | 0.0000 | 0.132 | `22 / 264` | **`0.0833`** `[0.056, 0.123]` | **`0.0110`** `[0.007, 0.017]` | `0.1212` |
| `B5_classical_cluster_bayes` | `noisy_k16` ($N=2000$) | 0.1777 | 0.0001 | 0.143 | `24 / 286` | `0.0839` `[0.057, 0.122]` | `0.0120` `[0.008, 0.018]` | `0.1200` |
| `B4_indep_bayes` | `noisy_k16` ($N=2000$) | 0.2537 | 1.2790 | 0.823 | `420 / 1645` | `0.2553` `[0.235, 0.277]` | `0.2100` `[0.193, 0.228]` | `0.1625` |
| `M2_cluster_aware` (s0) | `noisy_k16` ($N=2000$) | 0.1863 | 0.0320 | **0.283** | **`65 / 566`** | `0.1148` `[0.091, 0.144]` | **`0.0325`** `[0.026, 0.041]` | `0.1313` |
| `M2_cluster_aware` (5-seed mean) | `noisy_k16` ($N=2000$) | 0.1872 | 0.0337 | **0.290** | **`70.8 / 579.8`** | `0.1220 ± 0.0044` | **`0.0354`** | `0.1338` |

### Verdict on the 6× Ratio Claim
1. **Conditional 6.3× ratio is NOT robust (`VERIFIED CORRECTION`):** The `1.43%` oracle HCER on $N = 500$ came from a low-count binomial draw (`1 / 70`, 95% CI `[0.3%, 7.7%]`). At $N = 2,000$, the oracle's true conditional HCER is `8.33%` (`22 / 264`), shrinking the conditional ratio to **`1.38×–1.46×`** (`11.48%–12.20%` vs. `8.33%`).
2. **Matched-coverage ranking is nearly intact:** At matched coverages $c \in \{0.20, 0.40, 0.60, 0.80\}$, `M2_cluster_aware` trails `O2` by only `+0.25%` to `+1.01%` (`9.50%` vs. `9.25%` at $c=0.20$; `13.13%` vs. `12.12%` at $c=0.40$).
3. **What *IS* highly robust is threshold-crossing overconfidence & unconditional tail-error inflation:** Despite tiny average divergence (`KL = 0.0320` nats), `M2` emits $\ge 0.90$ confidence on **`28.3%–29.0%`** of worlds versus the exact oracle's **`13.2%`** (`312 / 566 = 55.1%` of `M2`'s high-confidence predictions occur where the exact oracle is *below* 0.90!). As a result, **`M2` commits ~3.0×–3.2× as many total high-confidence errors** (`65–71 / 2000 = 3.25%–3.54%` vs. `22 / 2000 = 1.10%`, non-overlapping Wilson 95% CIs `[0.026, 0.041]` vs. `[0.007, 0.017]`), and at $\tau = 0.95$ commits **5.6×–7.0× as many total errors** (`28 / 295` vs. `4 / 78` for `O2`!).

---

## 2. Multi-Threshold Audit (`noisy_c080_k16_n2000`, $N = 2,000$)

| Threshold $\tau$ | `O2_single_world` ($e/n$, HCER, $C_\tau$) | `B5_classical_cluster_bayes` | `B6_robust_shift_g15` | `M2_cluster_aware` (s0) | `B4_indep_bayes` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.70** | `185 / 1137` (`16.27%`, $C=0.569$) | `187 / 1147` (`16.30%`, $C=0.574$) | `139 / 998` (`13.93%`, $C=0.499$) | `292 / 1403` (`20.81%`, $C=0.702$) | `512 / 1859` (`27.54%`, $C=0.929$) |
| **0.80** | `81 / 702` (`11.54%`, $C=0.351$) | `85 / 719` (`11.82%`, $C=0.359$) | `51 / 514` (`9.92%`, $C=0.257$) | `169 / 1029` (`16.42%`, $C=0.514$) | `470 / 1765` (`26.63%`, $C=0.882$) |
| **0.90** | `22 / 264` (`8.33%`, $C=0.132$) | `24 / 286` (`8.39%`, $C=0.143$) | `9 / 126` (`7.14%`, $C=0.063$) | `65 / 566` (`11.48%`, $C=0.283$) | `420 / 1645` (`25.53%`, $C=0.823$) |
| **0.95** | `4 / 78` (`5.13%`, $C=0.039$) | `5 / 87` (`5.75%`, $C=0.043$) | `1 / 15` (`6.67%`, $C=0.007$) | `28 / 295` (`9.49%`, $C=0.147$) | `371 / 1526` (`24.31%`, $C=0.763$) |
| **0.99** | `0 / 0` (`NaN`, $C=0.000$) | `0 / 0` (`NaN`, $C=0.000$) | `0 / 0` (`NaN`, $C=0.000$) | `1 / 25` (`4.00%`, $C=0.013$) | `274 / 1295` (`21.16%`, $C=0.647$) |

---

## 3. Local Posterior Error Characterization (`noisy_c080_k16_n2000`)

- **Quantile skew (`M2_cluster_aware`):** Median local error $|\epsilon_i| = 0.0671$, 95th percentile = **`0.1955`**, 99th percentile = **`0.2707`**, max = **`0.4272`**, tail conditional mean (top 5%) = **`0.2448`**, even though mean KL is only `0.0320` nats!
- **Where severe local errors concentrate (stratified diagnostics):**
  - Top-5% worst error worlds are **99% non-unanimous** (conflicting reports across clusters), have low mean empirical reliability ($\bar{r} = 0.512$), and are **82.0% overconfident** relative to the exact oracle (mean predicted confidence `0.748` vs. oracle `0.615`).
  - Under 50% partial provenance (`dev_partial_vis50`), `M2_cluster_aware`'s 95th-percentile local error jumps to **`0.5244`** (100% non-unanimous, 68% overconfident).

---

## 4. Theoretical Safety Bridge: Pinsker's Inequality vs. Decision-Margin Crossings

For any single binary world $i$ with exact reference posterior $p^*_i$ and approximation $p_{\theta,i}$, Pinsker's inequality provides a valid **pointwise** bound:

$$
\epsilon_i = |p_{\theta, i} - p^*_i| \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}\big(p^*_i \Vert p_{\theta, i}\big)}.
$$

For a safety or abstention decision threshold $t \in (0, 1)$, disagreement between the approximate and oracle binary decision $\mathbf{1}[p_{\theta, i} \ge t] \neq \mathbf{1}[p^*_i \ge t]$ can occur **only if** the local error reaches or exceeds the oracle's decision margin:

$$
|p_{\theta, i} - p^*_i| \ge |p^*_i - t|.
$$

Combining both inequalities yields a **per-instance** sufficient safety condition: whenever $`D_{\mathrm{KL}}(p^*_i \Vert p_{\theta, i}) < 2 (p^*_i - t)^2`$, the approximate predictor cannot cross decision threshold $t$.

### Why Average KL Does NOT Provide a Uniform Tail Guarantee (Verified Counterexample)
By Jensen's inequality (concavity of $\sqrt{\cdot}$), bounding dataset-average KL $`\overline{D}_{\mathrm{KL}} = \frac{1}{N}\sum_i D_{\mathrm{KL}}(p^*_i \Vert p_{\theta, i})`$ does **not** bound $`\max_i \epsilon_i`$:
- **Constructed Counterexample (`results/E2-TAIL-RISK-003/summary.json`):** 980 worlds have $p^* = p_\theta = 0.80$ ($`D_{\mathrm{KL}} = 0`$); 20 worlds (2%) have $p^* = 0.45$ (below 0.5) while $p_\theta = 0.95$ (crossing both $t=0.50$ and $\tau=0.90$).
- Average KL is tiny (**`0.0197` nats**, for which naively applying $`\sqrt{\frac{1}{2}\overline{D}_{\mathrm{KL}}}`$ would suggest `0.099`), yet actual $`\max_i \epsilon_i = \mathbf{0.5000}`$ ($`\le \sqrt{\frac{1}{2} \max_i D_{\mathrm{KL}}} = 0.7009`$, confirming pointwise Pinsker holds with zero violations across all empirical worlds!) and expected $`\mathrm{HCER}_{0.90} = \mathbf{55.0\%}`$!

This exact gap motivates margin-sensitive evaluation and E4 conservative guardrail stress testing rather than relying on average KL or average Brier score.

---

## 5. Mitigation Baselines Joint Evaluation (`E2-MITIGATION-001`, `PRELIMINARY RESULT`)

Distinction of concepts:
- **Calibration** (`M2_temp_scaled`, $T = 0.960$ fitted strictly on held-out `cal_dep`): rescales logit sharpness globally.
- **Ensemble disagreement** (`M2_ensemble5`): empirical variance across 5 random initializations (NOT a formal epistemic uncertainty guarantee).
- **Training-distribution shift coverage** (`M2_mixed_provenance`): explicitly exposes the model to missing provenance during training.
- **Robust likelihood mixture** (`B6_robust_shift_g15`, 4 params): explicitly models latent drift probability $\gamma = 0.15$.
- **Selective prediction / abstention** (`M2_conservative_abstain`): shrinks predictions toward 0.5 proportionally to ensemble standard deviation.

| Model | Params | `dev_dep` (100% Prov) Brier / HCER90 | `noisy_k16` ($N=2000$) Brier / KL / HCER90 ($e/n$) | `dev_partial50` Brier / HCER90 ($e/n$) | `dev_hidden00` Brier / NLL / HCER90 ($e/n$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `O2_single_world` | 0 | 0.1424 / 3.65% | 0.1777 / 0.0000 / 8.33% (`22/264`) | 0.1489 / 10.34% (`61/590`) | 0.1629 / 0.5821 / 13.27% (`90/678`) |
| `B5_classical_cluster_bayes` | 3 | **0.1421** / 4.17% | **0.1777** / **0.0001** / 8.39% (`24/286`) | 0.1495 / 10.40% (`62/596`) | 0.1636 / 0.5906 / 13.14% (`90/685`) |
| `B6_robust_shift_g15` | 4 | 0.1439 / 1.88% | 0.1791 / 0.0036 / **7.14%** (`9/126`) | 0.1465 / 9.63% (`50/519`) | 0.1575 / 0.5220 / 11.48% (`70/610`) |
| `M2_cluster_aware` (s0) | 21,505 | 0.1434 / 4.59% | 0.1863 / 0.0320 / 11.48% (`65/566`) | 0.1850 / 15.57% (`99/636`) | 0.2351 / 1.0723 / 22.21% (`163/734`) |
| `M2_temp_scaled` ($T=0.960$) | 21,506 | 0.1435 / 4.67% | 0.1872 / 0.0367 / 12.01% (`74/616`) | 0.1862 / 16.10% (`105/652`) | 0.2368 / 1.1085 / 22.48% (`167/743`) |
| `M2_ensemble5` | 107,525 | 0.1429 / 4.23% | 0.1869 / 0.0328 / 11.89% (`68/572`) | 0.1557 / 10.23% (`57/557`) | 0.1553 / 0.5206 / 10.49% (`56/534`) |
| `M2_mixed_provenance` | 21,505 | 0.1448 / **1.54%** | 0.1925 / 0.0368 / 10.98% (`58/528`) | **0.1460** / **6.53%** (`23/352`) | **0.1484** / **0.4517** / **2.15%** (`6/279`) |
| `M2_conservative_abstain` | 107,526 | 0.1429 / 3.73% | 0.1857 / 0.0270 / 11.63% (`60/516`) | 0.1523 / 8.20% (`35/427`) | 0.1571 / 0.4917 / 6.01% (`23/383`) |

### Key Mitigation Takeaways
1. **Stationary temperature scaling FAILS under epistemic shift (negative result):** Fitted on stationary `cal_dep`, $T = 0.960 < 1$ sharpens logits slightly, making OOD noisy-copy, partial-provenance, and hidden-provenance errors **strictly worse** (`65 → 74`, `99 → 105`, `163 → 167`).
2. **Classical `B5` & `B6` dominate when provenance is fully observed (even at OOD $k=16$):** When provenance is 100% observed, 3-param `B5` eliminates neural OOD extrapolation errors completely (`24/286` vs `65/566`), and 4-param `B6_robust_shift_g15` cuts high-confidence mistakes even further (`9/126`, `0` worlds overconfident by $>0.05$) at a minimal Brier cost (`+0.0014`).
3. **Under partial or hidden provenance, `M2_mixed_provenance` and ensembling deliver massive gains without trivial abstention:** `M2_mixed_provenance` cuts hidden-provenance high-confidence errors by **96%** (`163 → 6` while retaining `27.9%` coverage and achieving the lowest Brier `0.1484` and NLL `0.4517` of all models!), while `M2_ensemble5` alone (never trained on hidden provenance) still cuts hidden-provenance errors by 66% (`163 → 56`) due to OOD seed disagreement.
