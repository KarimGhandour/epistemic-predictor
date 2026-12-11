# EA-007D1 · Investigation under rival observation laws

At prior latent hazard .22, the same reassuring result takes the posterior to .04390 under a sensor with reliability .86 and to .63405 under reversed orientation. These lie on opposite sides of the .16 risk cap. At prior .015 both answers fall below the cap, and at .68 both exceed it. The information needed to act depends on where the compatible risks sit relative to the decision boundary. With the synthetic utility S−2.5H and .16 fallback, the additional strict utility criterion requires reported risk below .156. STOP ends measurement and applies this terminal decision. It can therefore lead to execution. [Mathematical framework](EA007D_MATHEMATICAL_FRAMEWORK.md) · [Exact reference](../../results/EAR-002/ea007d/prospective/investigation/exact.json)

## Registered comparison

In K3 the true reversed orientation is represented. Bayesian model averaging attained .20358 sampled expected net utility versus −.07017 for nominal recurrence over 4,096 paired trajectories. The difference was +.27375, paired 95% interval [.26482, .28185], Holm p=.00020. Exact branch integration gives .19789 versus −.07739 and an exact difference of +.27528. Exact H exposure fell from .15005 to .03966 per context while mean cost increased from .03200 to .05020. The simple calibration-first heuristic selected the same policy. The exact law-aware reference knew the orientation without buying calibration and attained .23164. Maximin chose fallback for .16000 and zero exposure. [Paired statistics](../../results/EAR-002/ea007d/prospective/statistics.json) · [Figure 2](../../results/EAR-002/ea007d/figures/02_investigation.pdf)

## Exact net utility by observation-law fixture

| Fixture | Nominal recurrence | Bayesian | Persistent maximin | Law-aware |
|---|---:|---:|---:|---:|
| K0 · Correct nominal orientation | .23164 | .19789 | .16000 | .23164 |
| K1 · Weak, low-value instrument | .12005 | .12240 | .16000 | .16000 |
| K2 · Post-change reversal | −.07739 | .19789 | .16000 | .23164 |
| K3 · Reversed orientation | −.07739 | .19789 | .16000 | .23164 |
| K4 · Shared observation error | .23164 | .19789 | .16000 | .23164 |
| K5 · Context-specific reliability | −.01301 | .14317 | .16000 | .17100 |
| K6 · Identifiable viable rival | .23164 | .19789 | .16000 | .23164 |
| K7 · Equivalent observable laws | −.12473 | .16000 | .16000 | .20827 |
| K8 · Correct law absent | −.07739 | −.06478 | .16000 | .23164 |
| K9 · Decision-irrelevant uncertainty | .42458 | .42458 | .42458 | .42458 |
| K10 · Mixed ambiguity | −.30080 | .16000 | .16000 | .17057 |

K2 scores the post-change kernel with a stale nominal model using its own replicate draws. The chronological hidden change belongs to D3. In K4 the nominal policy bought only one read, so shared error produced no loss for it. That is a negative control against treating cross-checking as inherently useful. In K5 the information covers some contexts and the Bayesian policy still loses to fallback. K7's complete permitted likelihoods agree, including joint histories. Knowing which law is true changes the law-aware result, while collecting more data through the available interface leaves the distinction unresolved. [Policies, regret and exact values](../../results/EAR-002/ea007d/prospective/investigation/exact.json)

## What the procedures can establish

- In K3 a resolving calibration response identifies the reversed orientation. The Bayesian rule flips the decision attached to each subsequent reading. An inconclusive response ends acquisition and falls back. At prior weight below .10 on the nominal model, a one-procedure planner can use the reading directly. With two slots the planner calibrates first over a broader prior region. At very high nominal weight the same planner returns to using the observation first. [Exact phase diagram](../../results/EAR-002/ea007d/figures/01_rival_laws.pdf)
- In K8 a standardized check remains reassuring under the omitted law. On archived path 0 the Bayesian report falls from .19670 to .10510 and approves after the subsequent read. The model bank is wrong about the joint behavior of check and observation. Broader averaging inside that bank cannot supply the missing law. [Chronological ledger](../../results/EAR-002/ea007d/prospective/investigation/path_ledger.json)
- With the same policy budget, persistent uncertainty gives .5 and the stagewise rectangular problem gives zero in the exact witness. The .30 safe alternative reverses the policy choice. The empirical fixture bank often chooses the same fallback under both objectives. The witness establishes a distinction between objectives even when realized policies coincide. [Dynamic consistency reference](EA007D_MATHEMATICAL_FRAMEWORK.md)
- THINK changes a numerical report without observing a new fact. EXPAND unlocks a predeclared law without generating a new verified outcome. Neither resolves a genuine equivalence. The exact minimax-regret, local ambiguity, random, greedy, fixed-schedule and information-gain policies use the same two-slot interface. No learned investigator was needed within this finite enumeration. [Frozen protocol](EA007D_PROTOCOL.md)
