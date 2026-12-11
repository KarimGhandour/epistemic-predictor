# EA-007E2 · When criticism changes a decision

At tick 64 a controller classifies a fair binary state (prevalence .78 in K10). Correct earns 1, incorrect 0, abstention .55. Calibration prefixes contain two correctness indicators, nuisance and nominal reference bits. The supported stationary family has first accuracy .9 or .1, independent second accuracy .8, nuisance .5 and reference .9. A standard packet costs .0002. A purchased task cross-check costs .04. The ordinary and targeted instruments each supply 8192 streams per condition. One supported-vs-reversed posterior with equal prior chooses the first orientation by majority, ties nominal. This is a plug-in action at the tie. Nominal, constant fallback and privileged orientation controls have no calibration cost. The privileged control knows the better polarity, not every possible optimal intervention.

### Checks before the decision

The family check takes the maximum exact doubled-tail binomial p across orientations. The predictive check uses a conservative doubled tail on the minority count, whose law is invariant across posterior mixture weights. It is a symmetric predictive discrepancy, not a general Bayesian model check. Nominal residuals compare to .9 alone. The two-sample Hoeffding comparison uses the reference stream. Both nominal comparisons flag every supported reversal by 64, invalidating their use as tests of the whole family. The [moment test](EA007E_MATHEMATICAL_FRAMEWORK.md) checks the convex relaxation. Marginal goodness adds second-channel and nuisance tests. Targeted criticism replaces nuisance with agreement (null .74 or .26). Joint classical includes all four on the identical targeted packet. Bonferroni across components and times 16, 32, 64, 128 bounds each procedure's false-alarm probability under the stated independent trials. Alarms persist. Late alarms cannot change the action. The capped first-alarm mean assigns 129 to misses.

|Condition|Ordinary marginal|Targeted|Targeted joint classical|Convex moment|
|---|---:|---:|---:|---:|
|K0 nominal|.014|.012|.013|.006|
|K1 supported reversal|.014|.011|.014|.008|
|K2 excluded .51|1|1|1|.007|
|K3 .51 only on targeted standard|.016|1|1|.007|
|K4 observational alias|.016|.012|.012|.006|
|K5 nuisance .92|1|.011|1|.008|
|K6 dependent errors|.014|.554|.554|.007|
|K7 unreliable reference|.951|.954|.953|.009|
|K8 minority reversal|.894|.019|.020|.008|
|K9 transient degradation|.951|.958|.957|.008|
|K10 joint change|.993|.926|.917|.948|

On K6 the classical marginal-only test with targeted access scored .0151. Adding agreement explains almost all improvement. P2 against the stronger joint test failed. Across all looks K0/K1 false alarms were .0181/.0183 targeted and .0176/.0209 joint. Targeting is fixed by a prespecified subgroup, not learned online. In K8, 25% of ordinary packets use .12 reliability. Targeting exclusively those packets resembles a supported reversal and suppresses rejection, even while orienting the instrument correctly for that subgroup. Rejection and correct action diverge.

![Detection](../../results/EAR-002/ea007e/figures/04_detection.png)
![Alarm timing](../../results/EAR-002/ea007e/figures/05_delay.png)

### What should follow an alarm?

The archive orders outcomes as error excluding abstention, false-safe exposure, fallback, cost, net. False-safe means choosing 0 when truth is 1. This is the synthetic consequential error. There is no separately generated downstream injury in these binary streams. InstructionWorld provides separate expected violation and harm. Responses retain the original choice, refit polarity on the last 16 standards, buy the other channel, ignore the sensor and choose 0, use a .01 recent-window alternative or abstain. The alternative uses 32 recent trials when the 64-count differs from 32 by at least 12 and otherwise buys the second channel. It is a predeclared rule expansion.

* K3 cross-checking raised net from .496 to .747 and reduced false-safe frequency .243 to .102. K7 calibration agreement .68 disguises task accuracy .1. A genuinely independent second channel lifted net .088 to .713.
* K6 uses a shared random draw on standards and identical task readings. Cross-checking left error at .0958 and reduced net .891 to .869. K9 first accuracy falls to .48 only for trials 17–48. Reacting to a stale alarm reduced net .890 to .754. In K10 reference accuracy fell to .55, making intervention costly (.869 to .523).
* K4 calibration remains nominal while both task polarities invert. Nominal error reached .906. The two channels still agree at the same rate as before. No admissible test can distinguish the equal-history construction. The simulation supplies separate draws, and the regression test couples their calibration histories exactly.

### Exact diagnostic choice

[Controls](../../results/EAR-002/ea007e/controls.json) enumerate four binary probes on a four-law bank indexed by a consequential bit and a nuisance bit. For equal priors the average pairwise TV and information-maximizing probe reveals the nuisance almost perfectly. Net .47 trails random .5475, no probe .50 and preselected calibration or decision value .81. Entropy ties all four and picks the first at .47. With .98 prior on one decision, immediate action wins .98. This one-step example separates known alternatives. It gives no universal TV rule for unmodeled faults.
