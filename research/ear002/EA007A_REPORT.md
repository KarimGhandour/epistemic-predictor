# EA-007A decision geometry

The exact laboratory makes two differences concrete. A forecast with mean squared error .02292 still selected the same action, and moving it closer to the facts lowered the error to .00367 without changing the action. Changing H from .201 to .199 across the .20 cap caused an unsafe approval. Another case holds expected scalar utility at .49 while reversing predicted feasibility. In a separate construction, mean squared error fell from .00766 to .00000544 while feasible regret rose from zero to .38. Identical .25 marginal failure probabilities led to joint event risks .0625 under independence and .25 under common shocks. [Exact decision cases](../../results/EAR-002/ea007/analytical/decision_cases.json) · [Decision regions](../../results/EAR-002/ea007/figures/01_decision_regions.png)

## Matched training and specification changes

The full-information design gives each verified method the same 61,440 synthetic outcome vectors per fit. It compares conditional direct reward optimization, a consequence model trained through a decision surrogate, a joint objective, a tail-of-regret surrogate, proper factual prediction and a nonlinear ridge baseline. The factual, decision, joint and tail fits share 240 updates and width. The direct actor also sees the preference variables and uses an expected policy-value objective on those measured outcomes. The proxy actor's supervision deliberately substitutes D for H. The data support isolating objective effects within the verified models with more scope than an off-policy comparison. The engineered model classes and optimization algorithms still differ.

| True feasible regret | Factual | Verified direct | DFL | Joint | Tail DFL | Ridge |
|---|---:|---:|---:|---:|---:|---:|
| Familiar scalar | .0034 | .0246 | .0238 | .0049 | .0121 | .0034 |
| Interpolated weight | .0031 | .0348 | .0332 | .0063 | .0145 | .0030 |
| Extrapolated weight | .0017 | .0070 | .0182 | .0093 | .0108 | .0047 |
| Unseen threshold | .0124 | .0489 | .0420 | .0154 | .0395 | .0178 |
| Novel weight and cap | .0028 | .0083 | .0091 | .0051 | .0084 | .0052 |
| Changed available actions | .0030 | .0191 | .0189 | .0044 | .0096 | .0030 |
| Changed risk mechanism | .0362 | .0353 | .0375 | .0315 | .0459 | .0370 |

The prespecified factual minus joint contrast across unseen specifications was −.00431 [−.00617, −.00249], Holm p=.02344. Factual minus verified direct under the new hazard mechanism was +.00089 [−.00698, .00858], Holm p=.64063. Ridge was competitive in familiar and interpolated choices. The mechanism change increased factual H KL from .0027 to .0266. Lower violation rates for decision-only approaches often accompanied much higher fallback. At the familiar cap, pure DFL chose H=.0325 with 70.2% fallback, while factual prediction chose H=.0998 with 38.8% fallback and higher useful utility (.3899 versus .3262). The proxy actor's selected H was .4011 at the familiar scalar setting. [Raw matched training](../../results/EAR-002/ea007/prospective/decision_geometry/) · [Regret and frontiers](../../results/EAR-002/ea007/figures/03_objective_transfer.png)

## Recovery and audit selection

The convex affine calibration preserved all 1,280 constrained decisions. Four fits moved substantially, and four returned the identity map. In held-out familiar contexts, mean H KL fell from 1.1245 to .5870, with mean scalar regret near .024 in both. The improved probabilities remained much worse than those from factual training. At the changed threshold, regret rose from .0420 to .0581 after recovery on the original scalar cells. The exact projection retains the false approval when forced to preserve it. Combining the preservation requirement with the independently known H=.201 is infeasible in that example. Recovering calibration in a region cannot guarantee correction of the decision that defines it. [Recovery diagnostics](../../results/EAR-002/ea007/figures/02_recovery_and_accuracy.png)

At equal 192-label allocation and 1,600 ordinary interactions per fit, the local influence analogue gave H KL .0304 versus .0469 under randomized allocation, and feasible regret .0557 versus .0823. The heuristic boundary allocation reached regret .0624 and the simple uncertainty allocation .0732. These are descriptive on this generator. The surrogate uses prospective context gradients and fitted margins, with no true risk supplied to it. It selects which executed rows to measure. It makes no claim about the target of outcome-dependent loss weighting, the published RCIF implementation, or a universal audit strategy. [All allocation results](../../results/EAR-002/ea007/prospective/statistics.json)
