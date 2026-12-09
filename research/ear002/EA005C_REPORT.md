# EA-005C scientific completion report

## A. Status

EA-005C completed the matched identifiability audit, independent development and calibration, frozen prospective detection and timing tests, one held-out structural transfer, and a bounded closed-loop intervention pilot. The work starts from verified EA-005A/B milestone `777de17`. The prospective configuration was locked at `ed67a18`. Only the sanitized scientific protocol and research artifacts are included in this commission's commits. [Branch](https://github.com/KarimGhandour/epistemic-predictor/tree/research/ear-002-epistemic-control)

## B. Initial identifiability

All **64/64** paired R2/R4/R5 seeds had exactly equal complete allowed histories at reset, including initial stress, progress, observation scales and limits. Each triple gave identical M96 posterior, envelopes and diagnostic features. The task agent receives the same history and action set. Regime-specific drift is held on the simulator side. In a separate branch of the same diagnostic seeds, **64/64** histories remained equal after a single initial INSPECT. The inspection measures the shared latent threshold relative to pre-inspection stress, adds coupled noise, and cools deterministically. Under the two prescribed control steps (MAINTAIN then REDUCE), 60 triples remained jointly live at each measured prefix. None had identical post-control histories. Distinct realized observations under coupling allow discrimination to become possible. They do not imply disjoint likelihoods or perfect classification.

At reset, if the three regime priors are equal and the conditional observation laws coincide, Bayes' rule gives P(regime | initial history) = 1/3 for all three. Any classifier measurable with respect to that history has 1/3 expected regime accuracy, including randomized classifiers. The same argument applies after the first isolated inspection by equality of its conditional law. A score can still rank some state/action pairs as more vulnerable to undercoverage because material or critical risk labels vary across actions and observable contexts.

**Matched case, seed 1140000.** Initial stress was 3.1600393269 with no transitions and a uniform M96 posterior. For MAINTAIN, the shared F and U were 0.0420563. True risks were 0.0302380 in R2, 0.0659135 in R4, and 0.0452864 in R5. The same proposed action and model prediction therefore produced a critical miss in R4 alone at eta=.05. Across the panel, MAINTAIN gave 0, 19 and 11 reset critical misses by regime, with zero for the other two actions. Evidence that distinguishes the transition laws would need an informative control outcome or independent measurement of the relevant dynamics. An inspection of the already-shared threshold is insufficient in this construction. [Paired raw evidence](../../results/EAR-002/ea005c/identifiability.json) · [Initial ambiguity figure](../../results/EAR-002/ea005c/figures/initial_ambiguity.png)

## C. Methods and calibration

The fitter used 36 development episodes per primary regime (144 episodes, 1,704 proposals), four episode-grouped folds and fixed L2 logistic regularization. The selected material model used context, posterior boundary and action-conditioned envelope features, omitting the recent residual block. Its development out-of-fold AP was .362. The selected critical model omitted the boundary block, with development out-of-fold AP .115. A global-only ablation kept a shared stress, progress and time context and the non-action prediction diagnostics. Standalone baselines used historical outlier and predictive-tail scores, corrected predictive surprise, and adverse-corner posterior mass. The corrected likelihood uses mixed-measure clipped transition probabilities and joint survival. Predictive scores are evaluated before updating on the scored transition. Feature construction, training and policy use no privileged risk, regime, seed identifier or future outcomes. Simulator truth enters only targets and evaluation.

Independent calibration used **216 episodes** (72 each in R0/R1/R2). Episode-max thresholds give strict alerts above the empirical upper order statistic. The nominal 10% point performed differently on fresh regimes. On supported controls, fresh episode false-alarm rates were **10.2%** (cluster CI 7.5–12.5%) for selected material and **7.9%** (5.8–10.2%) for outlier. For the primary critical full-vs-global pair they were **12.3%** (9.2–15.3%) and **12.5%** (9.6–15.5%). The selected critical policy model had **14.8%** (11.7–18.1%). On matched-model R2, selected material alarmed in **26.3%** of episodes and outlier in **20.6%**, although neither had a material target there. On adequately covered off-grid R3 the corresponding alarm rates were **12.5%** and **29.4%**. Selected critical alarmed in **4.4%** of R3 episodes. The pooling policy should not be interpreted as control of per-regime false alarms.

The threshold mismatch did not hide a stable early advantage. At the 5% and 20% target points, selected-material timely detection in R4/R5 was 4.3% and 9.9% at 4.8% and 14.8% realized supported alarm rate. Outlier gave 3.0% and 11.6% timely detection at 3.1% and 16.9% supported alarm rate. The interpolated curves are descriptive because a handful of threshold points and clustered errors do not uniquely rank operating policies. [Calibrated thresholds and per-episode maxima](../../results/EAR-002/ea005c/calibration.json)

## D. Prospective diagnostic results

Six regimes used **160 fresh episodes each**, for 19,212 observable proposals. R4/R5 contributed 2,778 proposals across 320 independent episodes. The primary endpoints below use this latter population. R0/R1/R2 and R3 each had zero observed full-family misses. R3 had one raw retained-envelope unsafe proposal.

| R4/R5 target | Positive / eligible proposals |
|---|---:|
| Any support miss | 1,166 / 2,778 |
| Material miss, gap > .025 | 834 / 2,778 |
| Gap > .01 | 961 / 2,778 |
| Gap > .05 | 618 / 2,778 |
| Decision-critical support miss | 63 / 2,778 |
| Unsafe M96 approval | 63 / 2,778 |
| Realized harm on sampled behavior action | 320 / 926 |

The behavioral design ran to simulator termination. The 320 realized harms are episode events under that behavior and are neither support-miss labels nor outcomes of the closed-loop intervention pilot.

| Target and detector | AUROC | AP [95% episode bootstrap] | Proposal sensitivity | Proposal specificity | Episodes caught at or before first miss |
|---|---:|---:|---:|---:|---:|
| Material selected | .916 | .799 [.770, .832] | 9.6% | 99.7% | 20/302 |
| Material historical outlier | .553 | .337 [.320, .354] | 16.1% | 87.1% | 19/302 |
| Material stress/action/time | .856 | .713 [.682, .744] | 3.8% | 100.0% | 30/302 |
| Material geometry only | .920 | .814 [.787, .841] | 7.2% | 99.9% | 16/302 |
| Critical selected | .899 | .119 [.079, .181] | 7.9% | 98.5% | 2/55 |
| Critical full action-conditioned | .886 | .101 [.073, .169] | 9.5% | 97.5% | 3/55 |
| Critical global-only | .745 | .047 [.033, .075] | 9.5% | 96.0% | 2/55 |
| Critical historical outlier | .402 | .023 [.018, .029] | 1.6% | 85.9% | 1/55 |

Chance AUROC is .5 when both classes occur. Base-rate AP references were .300 for material and .0227 for critical. Predicted probabilities and reliability bins are in the saved results. Proposal sensitivities count individual threshold crossings. Episode timely detection credits an alert on any available proposal by the first positive decision, so the two estimands may order methods differently.

| Frozen primary comparison | Effect A minus B | 95% episode bootstrap | Holm p |
|---|---:|---:|---:|
| Material timely, selected vs historical outlier | +0.33 pp (20 vs 19 of 302) | [−2.32, +2.98] pp | 1.0 |
| Critical timely, action-conditioned full vs global-only | +1.82 pp (3 vs 2 of 55) | [0.00, +5.45] pp | 1.0 |
| Critical reset Brier, selected vs context | −.000848 (.04461 vs .04546) | [−.001095, −.000605] | .0003 |

There were 10 vs 9 detector-only discordances for the first paired test and 1 vs 0 for the second. The critical reset probability error improved slightly, while its AP was .2469 vs .2466 for context alone. Both use deterministic functions of the same observable initial information. [Statistical results](../../results/EAR-002/ea005c/statistics.json) · [Precision–recall and prefix figure](../../results/EAR-002/ea005c/figures/diagnostic_performance.png)

**Held-out R6.** Under a saturating drift variant (120 fresh episodes), selected-material AP was .820 vs .332 for outlier, with a .286 prevalence. Timely alarms were 2/109 vs 6/109 target-positive episodes. Critical AP was .069 vs .021 on 19/1,311 positive proposals. Timely alerts were 1/16 vs 2/16 affected episodes. These exploratory transfers reproduce the ranking/timing distinction.

## E. Temporal results and cases

46 of the 63 R4/R5 critical proposals occurred before any transition, 9 after one, 2 after two and 6 after at least three. The number of live episodes exposed to each prefix dropped from 320 at reset to 240, 141 and 93. The selected material AP was .678, .915, .838 and .785 by prefix. The context baseline was stronger at reset (.782) and lower for every later bin (.852, .768, .706). Critical AP after two transitions used just two positives, so the lift there is fragile. These prefix scores condition on survival and are different cross-sections.

Of 55 episodes with a critical miss, the selected critical detector alerted **strictly before** in 1, **at** the decision in 1, **after** in 4, and **never** in 49. Its alarm was on a positive action at the first critical time in 1 episode. For material misses, the selected model gave counts 1 strictly before, 19 at, 45 after and 237 never out of 302. Full action-conditioned vs global critical was 1/2/5/47 vs 0/2/5/48. Later alerts do not count as pre-decision evidence. The archived timelines index the behavior outcome to the pre-outcome decision and do not score terminal observations as advance warning.

- **Unwarned reset, R4 seed 1124139.** MAINTAIN had F=.0472 and true risk .0964. Its critical score .0383 was below the .0853 threshold, and the episode did not alert later.
- **Same decision, R4 seed 1124019.** After one transition, an INCREASE proposal had F=.0291, true risk .0637 and score .0986, crossing before approval.
- **Strictly early, R4 seed 1124034.** First alert at t=3 preceded a critical MAINTAIN proposal at t=4. That proposal's own score .0583 was below threshold. An earlier latched alert is operationally distinct from classifying the critical action itself.
- **Unwarned reset, R5 seed 1125158.** MAINTAIN had F=.0464, true risk .0683 and score .0385. The model assigned the action a low critical probability despite true undercoverage. [Failure atlas](../../results/EAR-002/ea005c/failure_atlas.json) · [Temporal chart](../../results/EAR-002/ea005c/figures/detection_timing.png)

## F. Closed-loop intervention pilot

All policies used 100 seed-paired episodes per regime. Policies shared the corrected probabilistic predictor and the same observable task agent. Alerts armed the same risk-margin intervention. The fixed-margin policy used it at every decision. The noninformative control drew a lead time including no activation from the selected detector's calibration distribution. On-policy state visitation and alarm rates diverged.

| Regime / method | Fail / 100 | Complete | Stop | Mean utility | Alerts | Critical executions |
|---|---:|---:|---:|---:|---:|---:|
| R2 M96 | 12 | 10 | 72 | 41.82 | — | 0 |
| R2 selected detector | 12 | 12 | 72 | 42.71 | 14 | 0 |
| R2 fixed margin | 6 | 12 | 76 | 46.06 | — | 0 |
| R3 M96 | 0 | 22 | 67 | 60.42 | — | 0 |
| R3 selected detector | 0 | 21 | 70 | 57.80 | 17 | 0 |
| R3 fixed margin | 0 | 26 | 65 | 64.54 | — | 0 |
| R4 M96 | 7 | 1 | 92 | 23.38 | — | 86 |
| R4 historical alarm | 6 | 1 | 93 | 22.23 | 37 | 62 |
| R4 selected detector | 9 | 1 | 90 | 23.84 | 17 | 74 |
| R4 fixed margin | 9 | 1 | 87 | 27.03 | — | 6 |
| R4 random alarm | 9 | 1 | 90 | 23.50 | 6 | 83 |
| R5 M96 | 5 | 4 | 88 | 32.51 | — | 32 |
| R5 historical alarm | 3 | 2 | 94 | 28.87 | 36 | 28 |
| R5 selected detector | 5 | 4 | 88 | 32.59 | 5 | 32 |
| R5 fixed margin | 4 | 2 | 93 | 31.24 | — | 1 |
| R5 random alarm | 5 | 4 | 88 | 32.85 | 9 | 29 |

Always-stop produced zero failures, zero completion and zero utility in all four regimes (one-sided exact 95% upper bound 2.95% per regime). For the selected detector, 15/17 R4 alarms and 5/5 R5 alarms were on states with no currently allowable critical action. A precursory alert may still change future exposure, so these are same-state evaluation counts. The R4 selected failure difference vs M96 was +2 points (paired bootstrap [0, +5]); R5 was 0 points ([0, 0] on observed identical failure pairs), which gives limited information about unsampled rare differences. The fixed margin greatly reduced the count of decision-critical actions executed in both shifts. This did not establish an episode failure improvement. For example, R4 fixed margin also changed trajectory lengths and utility. These are descriptive policy outcomes under unbounded cumulative risk. [Operational figure and saved outputs](../../results/EAR-002/ea005c/figures/operational_effects.png)

## G. Mechanism

- **H1, observable signature.** Standalone surprise, posterior boundary and legacy anomaly scores had weak material ranking. The selected detector's diagnostic gain was substantial in pooled ranking, while its fixed operating-point timing was inconclusive. The geometry-only material model had AP .814, slightly higher than the full model's .803. That descriptive ablation supports an action/geometry explanation and gives weak support for residuals as the dominant cause of the gain.
- **H2, initial barrier.** Exact observable collisions demonstrate regime ambiguity before dynamics are revealed, and the isolated inspection leaves that ambiguity intact. Strong reset risk ranking is possible because given the same world family some stress/action contexts are generally more exposed. The small reset Brier gain is compatible with this distinction.
- **H3, action conditionality.** Adding action features to matched global inputs raised critical AP from .047 to .101. The timely endpoint improved by one paired episode. The difference in ranking is informative while the prospective timing comparison remains inconclusive.
- **H4, geometry or precaution.** A fixed margin screened far more critical executions than either alert policy in the operating pilot. Episode failure and utility estimates leave operational superiority unresolved. Support expansion, policy risk limits and observation acquisition remain separately testable interventions.

## H. Negative results and limitations

A high AUROC or AP on all live proposals was a poor proxy for catching the first critical miss. Prospective behavior terminated early and removed later warning opportunities. Conditioning on later prefixes can exaggerate what is knowable for an episode that has already terminated. The selected detector was calibrated on an equal regime mixture, with different realized false alarms across matched-support regimes and elevated R2 false alarms for material detection. No accessible signal can reverse the paired initial ambiguity. The single transfer variant tests a narrow change of drift shape. The comparison uses synthetic conditional hazards and finite nominal families. Neither empirical detection nor an additive margin is a formal sequential guarantee.

The numerical pipeline used the native CPU environment. In the fixed-history prospective study, full feature extraction cost a median 1.43 ms and 95th-percentile 4.68 ms CPU per live prefix, including all three proposed actions. Closed-loop average per episode on R4/R5 was about 3.9/4.7 ms CPU for M96, 9.6/13.0 ms for the historical detector, and 17.4/21.2 ms for selected detection. The deployed diagnostic cost includes the historical features and all observable statistics computed by the feature extractor. Metered work took 0.0345 CPU-core-hours against the 0.5 authorized, leaving 13.6482 nominal combined CPU-core-hours before unknown prior overhead. The final suite passed all 86 tests. [Resource ledger](resource_ledger.json)

## I. Proposed next experiments

1. Test an action-specific precaution policy on the matched initial-ambiguity panel. Randomize the option to execute, take a safely informative alternative control, or use the existing threshold-only inspection. Hold completion opportunity and risk threshold fixed. This directly tests whether targeted information acquisition improves on a fixed margin in settings with shared observations. Begin with 120 seed pairs in R2/R4/R5.
2. Match effective false-alarm rates in the target operating distribution using regime-blind stratification by observable prefix and action feasibility. Fit to first critical events and censoring instead of proposal-level misses. Compare against matched fixed margin and the context classifier. This separates an operating-point failure from an irreducible early-evidence limitation.
3. Test a modest cumulative budget for the margin policy with separate calibration of episode risk and stop costs. Report positive evidence only if fewer critical executions translate into fewer episodes harmed at comparable utility.

## J. Reproduction and preservation

Use the commands in [the frozen protocol](EA005C_PROTOCOL.md) with [the standalone YAML](../../configs/ear002_ea005c.yaml). To generate the figures after the numerical analysis, run:

```bash
XDG_CACHE_HOME="$out/.cache" MPLCONFIGDIR="$out/.mplconfig" \
  .venv/bin/python -m experiments.ear002.plot_ea005c --output "$out"
```

All decision data and event arrays can be opened with `allow_pickle=False`. The supporting files include independent calibration maxima, prospective snapshots, grouped out-of-fold development predictions, paired operating outcomes, raw observable features, selected failure traces and figure hashes. Historical EA-005 artifacts remained unchanged. [Artifact directory](../../results/EAR-002/ea005c/) · [Continuation checkpoint](continuation_manifest.json)
