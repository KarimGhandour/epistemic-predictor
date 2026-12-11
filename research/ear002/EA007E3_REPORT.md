# EA-007E3 · Which part of investigation transfers?

### Finite comparison

The [benchmark card](EA007E_BENCHMARK_CARDS.md) separates original CUBE-NM from the sign-channel extension. Each policy sees the same current payoff, available actions, acquisition price, observation family and horizon unless explicitly frozen. The law-aware ceiling additionally receives polarity. Model-averaging uses the true 70/30 mixture frequency. The ARED-inspired competitor maximizes minimum payoff across both polarities. We solve directly over joint acquisition and decision trees, with either three required purchases or optional stopping. The [dual](EA007E_MATHEMATICAL_FRAMEWORK.md) uses exact branch probabilities without sampling or neural training. This is not a verified execution of published ARED.

|Specification|Frozen robust|Terminal update|Fixed three, robust|Flexible robust|Bayes|Stop|
|---|---:|---:|---:|---:|---:|---:|
|Base, reward 1, cost .045|.225|.225|.225|.225|.244|.180|
|Lower reward .85|.171|.171|.171|.180|.180|.180|
|Reward 3|.945|.945|.945|.945|1.002|.367|
|Six labels available|.225|.225|.225|.225|.244|.180|
|Cost .14|−.060|−.060|−.060|.180|.180|.180|
|Reward 2, cost .08, seven labels, default .34|.480|.480|.480|.480|.518|.340|

Values are sampled net means over 4096 common contexts. Unavailable guesses receive −1. The archive key “interpolate” denotes lower reward, without a learned range justifying an interpolation claim. T0 freezes both rules. T1 changes terminal decisions with design fixed. T2 and T3 coincide because supplying the specification immediately resolves the dynamic program. All designs need zero new labels for these changes. No evidence here establishes an advantage over an equally adaptable action-targeted policy.

On base, nominal achieved .237, myopic class information .229, calibration first .225, fixed coordinates .048, random .096 and privileged .386. Bayes attained .067 on its worse orientation against robust .205. The exact robust solution equalizes values near .225. Reversal alone gave .070 versus .236. Inverting features while leaving calibration faithful gave −.106 versus −.090 and rotating class truth gave −.089 versus −.077. Immediate default .18 dominated both under these omitted mechanisms.

![Horizon](../../results/EAR-002/ea007e/figures/06_stopping.png)

### Ablations

* P3 averaged five changes per case. The Bayes gain comes from a distribution-matched objective. Robust and Bayes both stopped immediately in the low-reward and high-price conditions and otherwise used three reads throughout. The high-price .240 robust gain over the fixed horizon comes entirely from STOP. No instance-specific stopping gain appeared on this grid.
* In 24 exploratory fits with 48 full sign vectors per class under known positive orientation, smoothed measurement frequencies supported reuse without new training. Across changes, mean net was .409 after replanning versus .350 frozen, .400 nominal replanning and .361 forced. The fitted model assumes sign inversion. The largest terminal payoff discrepancy from linear reward evaluation was below 1e−15.
* In a separate [factorial control](../../experiments/ear002/ea007e_factorial.py), 24 datasets of 2048 full simulated measurements train empirical class tables and direct per-action reward tables on identical histories. The latter sum observed full-information rewards for each terminal choice. Base identity rewards preserve the class counts, so rescaling and masking are lossless. With matched dynamic programming, all query and terminal choices matched exactly in every cell. Base payoff .236, expensive .180. This is a useful positive example of reuse on both sides, with no claim about bandit feedback.
* A separate exploratory alarm compares sign agreement on the first informative coordinate and a polarity check against its nominal binomial law. It requires labeled standards. Use the previous 64 cases as laboratory standards for the next 64 and charge .09 per evaluated case for the two measurements, treating reference labels as supplied. Across 63 transitions, alarms fired once on base, never under coherent reversal, always on the omitted law and changed world. Switching to fallback on alarm gave .153 versus .244 without checks on base and .090 versus −.106 on omission. Each batch can later serve as standards. This is descriptive and only controls each individual look. It cannot identify the replacement mechanism.
* On [archived LJER measurements](../../results/EAR-002/ea007e/acquisition.npz) an exact independent-channel planner fit three-category conditional response probabilities from 36 VB labels with unit smoothing. It sees each requested batch of ten verbatim verdicts as one positive, negative or missing feature. At a synthetic price .02 it bought 1.87 batches and earned .856 accuracy net of cost versus .854 for one optimized batch and .831 for three. At .12 it bought one on average (.763 versus .531 forced). No new queries were made. This retrospective reuse of P1 items is exploratory.

### InstructionWorld

The original D3 code and unchanged training, lab and acquisition budgets apply. Bayesian planning updates weights on nominal, reversed, faded and correlated channels. It can purchase a standard before choosing one or both readings. Probes cost .011, .015 or .026, calibration .010. A decision requires sufficient predicted net value and risk within its cap. Costs reduce operating utility. A separate shared 2400-case labeled panel tunes randomized cap mixtures, so deployment calibration is not free.

|Familiar, .30 net target|Net|H|Y|Fallback|Cost|
|---|---:|---:|---:|---:|---:|
|Conservative|.29924|.08048|.03291|.60565|0|
|Ordinary no probe|.29897|.08102|.03302|.60472|0|
|Calibration first|.29909|.08385|.03479|.57639|.01280|
|Nominal|.29867|.07785|.03229|.60242|.00268|
|Bayesian|.29916|.07746|.03224|.59953|.00334|
|Robust|.29874|.07792|.03223|.60358|.00180|

All six have 32 supported pairs. Bayesian realized H/Y frequencies were .07849/.03279. Evaluator risk above .23 and approval co-occurred on .11163 of contexts versus .12112 conservative. This common diagnostic threshold differs from fitted caps. It illustrates the gap between predicted feasibility and actual conditional risk. Expected Y difference −.00067 [−.00120, −.00020] is secondary. The nominal and robust comparisons do not establish that model averaging is uniquely responsible.

Under frozen sensor reversal H was .0816 versus .0805 conservative and net .2923 versus .2992. Excluded law gave .0825 versus .0805 and .2905 versus .2992. Held-out dependence gave .0765 versus .0805 and .2979 versus .2992. New instructions raised Bayes H to .1399 at .3525 net. No shifted utility gate was registered. The shared laboratory match does not guarantee transport. During the 240 post-change ticks the exploratory trigger achieved H .0920 and net .3203 versus frozen nominal .0992 and .3237. These operating points differ. P2 did not justify replacing the frozen investigator with a new test.

![Transfer](../../results/EAR-002/ea007e/figures/07_transfer.png)
