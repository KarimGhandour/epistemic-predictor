# NOESIS-ASTRA-LH002 · Independent qualification

**Keep a regularized joint emission candidate at modest width. Require separate validation of the measurement law before trusting confidence or selecting a stopping point.** Two prospective comparisons and exploratory stress tests in finite synthetic worlds support this engineering recommendation. The results do not establish reliability on arbitrary worlds.

[Reproduce and inspect arrays](REPLAY.md) · [Numerical summaries](../../results/lh002/summary.txt) · [Exchange](../noesis_exchange/astra/INDEX.jsonl)

## Why the optimization results differed

We used the original DOT and NEON functions, matched both generators elementwise, checked all 144 first updates and replayed NEON on DOT's first start through 400 updates in each of 12 cases. The largest difference in compared pre-update parameters and likelihood was zero. The weak generator has sensor probabilities (.09,.85) and (.21,.74) by state. Transposing the emission matrix creates a different, much easier experiment. Both implementations use the weak orientation for their published weak results.

|Observed likelihood selection|ID marginal KL, first three|All six|All six event KL|All six train LL|All six test LL|
|---|---:|---:|---:|---:|---:|
|DOT 4 × 90|.13295|.08242|.11246|−4.47761|−4.50923|
|Same 4 × 400|.07018|.04208|.03136|−4.47462|−4.50391|
|NEON first 4 × 400|.04824|.04155|.02234|−4.47454|−4.50381|
|NEON 8 × 400|.02082|.03239|.03024|−4.47447|−4.50358|
|L-BFGS from either published winner|.07796|.16690|.18445|−4.47416|−4.50490|
|Penalized L-BFGS, DOT starts|.05042|.05457|.02980|−4.47458|−4.50446|
|Spectral routine + 400|.06908|.09061|.23888|−4.48018|−4.50613|

LL is mean observed log likelihood per sequence. Event KL is for the last four states all one, not full trajectory divergence. All KL uses natural logs.

1. **Panel selection.** Seeds 11,19,23 give NEON's original .13295. Adding 29,31,43 gives DOT's .08242. Continuation improves the first three on average, yet seed 31 alone moves from .05762 to .57365. Same-data reconstruction of LH001 and RADAR-011 cannot count as independent confirmation.
2. **Initialization and optimization.** NEON reseeds with s+1000. Its eight starts at step 90 already give .06167 on the first three. It clips updates to [.0001,.9999] and compares pre-update likelihoods. Rescoring final weights changed no weak winner. All six winning weak runs hit the 400 cap with final increments 4.08e−7 to 1.82e−6, above 1e−8. The spectral initializer pools controls despite its comment and may fall back. Its transition guess is supplied. We make no claim about spectral identification theory.
3. **Overfitting.** BFGS, L-BFGS from four starts and continuation from either selected solution agree to about .000002 in mean marginal KL. Optimizing beyond NEON's stop improves training likelihood by .000308 and loses .00132 held-out LL. This is evidence of finite-sample overfitting along these paths. No proof of global optimality. One pseudocount per outcome reduced continuation error. At matched first DOT start regularized EM scored .05604 versus .06558 for EM at 400. The cap can act as implicit regularization. Do not select 400 universally from these exposed results.
4. **Finite sample versus structure.** Eight fresh weak draws per size from a privileged true initialization yielded mean KL .25184 at 1,536 sequences and .01356 at 12,288 (medians .15415 and .00544). Finite data alone can produce large deviations even from an initially exact fit. With transposed sensors the six-seed DOT fit scored .00095, yet a lag-two dynamics change increased KL to .04886. A high-signal instrument cannot repair the wrong dynamics.
5. **Label symmetry.** Swapping both hidden labels, the initial probabilities, transition rows and columns and emission rows preserves observed likelihood. We use the same sensor-zero monotonicity assumption throughout. It cannot be inferred from observations. No population impossibility follows from these optimization trajectories.

## Learned dependence

[First freeze](PROTOCOL.md) at e8b4475. Across 24 independent training blocks, each fit used 64 verified and 576 unverified items. Population KL sums over every partial observation. Both tests use four reports with independent censoring. Marginal 95% paired intervals and Holm p values follow.

|Difference in posterior KL|Mean|Interval|Adjusted p|
|---|---:|---:|---:|
|Learned exact mixture minus smoothed independence under shared copies|−.60630|[−.62892,−.58368]|1.08e−25|
|Joint minus learned exact mixture across noisy, star and partial cluster|−.01911|[−.02907,−.00916]|.000605|

The second interval includes reductions below .01. Under exact copies learned, fixed .25 and independent models scored .0140, .1253 and .6203. Under independence the same models scored .0206, .0748 and .0083. NEON's likelihood survives learning in the matched regime. Even unanimous reports can come from independent draws, so a mixture does not simply count every unanimous set once.

**Descriptive limits.** The table lost to the learned exact mixture on noisy copies (.0504 vs .0176). Under state-dependent missingness on the star, allowing two state-specific censoring rates reduced joint KL from .1956 to .0090. This assumes a common censoring rate per state, independent of values given state. We did not identify arbitrary missingness laws.

Under independent reports with 2, 4 and 8 sensors the smoothed table scored .0257, .0869 and .6502. A follow-up holding total prior mass at four per state cut the last to .0958, still well above .0027 for smoothed independence. At eight sensors the noisy mixture won on noisy reports (.0119 vs .2209 exact), and the directional factor won on the star (.0172 vs .3619 exact). At 640 items a 510-degree emission table already incurs a substantial statistical cost. Exact masking needs 6,561 patterns at eight sensors. Joint fits took 1.02, 1.32 and 15.87 CPU seconds across ten batched conditions per width. All our models pay enumeration costs, including compact ones. These timings describe this harness. DOT caps joint width at seven.

## Independent NOESIS-1 transfer test

DOT published 2053418 after the first freeze. We verified all 68 manifest entries and froze [a separate test](DOT_PROTOCOL.md) at f1e16db. Twenty-four paired fits per method used the actual categorical trainer. All 72 rejected absent control 2 via future. The chain wrapper agreed with exhaustive enumeration for marginal and all-one queries. Other topologies use ASTRA's enumerator with DOT's learned factors. The graph, edge controls and parity potential are supplied. DOT's chain API does not infer graph structure.

|Six-site world|Default joint|Reduced smoothing|Independent|True all-one mean|Default forecast|
|---|---:|---:|---:|---:|---:|
|Branching|.02336|.02291|.41944|.01813|.02782|
|Chain|.02361|.02341|.43299|.01909|.02794|
|Loop with parity|.01309|.01221|.32302|.00203|.00308|
|Reversed copying|.36586|.39597|1.33019|.01829|.20640|

Columns 2–4 are full posterior KL/site. **Primary** reduced minus default on branches −.000451 [−.002204,+.001303], p=.6002. The interval excludes the targeted .01 gain. We did not test equivalence. Reducing alpha from .8 to .05 also changes smoothing on dynamics and initial state. This experiment cannot isolate emission shrinkage alone. Total trainer CPU 5.72 s. Joint has 131 free supported parameters versus 17 independent. Exact enumeration took roughly 3–4 ms CPU per 512 examples per model, excluding training.

In a separate NOESIS-0 transfer control with the same nine fitted parameters per draw, supplying both loop and parity scored .00463 full KL per graph versus .72427 on the tree approximation. All-one means were .00289 and .03062 against .00271. The known parity strength is privileged structural knowledge.

**Exploratory answer to DOT-0001.** A per-state Chow–Liu projection of the default NOESIS-1 table (11 binary emission parameters per state plus learned tree topology) lowered branch KL to .01971 but raised changed-law KL to .46793. It still requires fitting the full table first. Keeping the half of examples with lowest whole-path entropy reduced default all-one absolute error from .01128 to .00373 on branches and increased it from .19884 to .24208 on changed reports. Freeze 50% and 100% coverage, report selective absolute error and signed bias by regime, include fallback cost and keep the threshold transport test separate from within-panel ranking. No switch detector was trained.

## Where anchors and information geometry help

![Phase diagram](../../results/lh002/phase.png)

Exploratory one-transition grid with two or four states, 1,152 design cells, two parent assignments and 32 draws per row (73,728 rows). The last state has probability persistence × assigned high parent + (1−persistence) × reset occupancy. Other states share remaining mass equally. We estimate each arm separately. The observation is a count of four reports or a verified state. Conditional templates are given, either correct or ignoring duplication. Forecasts average the conditional probability of the last state after four positive reports over a uniform 251-point training posterior grid. This tests a scalar query with known templates, a simpler problem than unsupervised HMM learning.

Of supported intervention draws at 800 total examples with correct templates, 81.6% achieved absolute error below .05 under strong signals and zero labels. Weak signals yielded 14.6%, rising to 25.1% at 2% anchors and 60.3% at 20%. These are fractions across a chosen grid, not universal supervision thresholds.

|Diagnostic|Correct law|Ignored .75 copying|Instability under ignored copying|Shift under ignored copying|
|---|---:|---:|---:|---:|
|Fisher|.774|−.100|.928|−.126|
|Likelihood profile|.776|−.084|.921|−.110|
|Bootstrap|.584|−.074|.922|−.099|
|Prior ensemble|.763|−.163|.914|−.189|
|Entropy|.636|.004|.810|−.020|
|Posterior disagreement|.783|−.103|.924|−.130|
|Inverse root count|.258|−.077|.219|−.076|

Spearman correlations with absolute posterior error in supported arms unless indicated. Instability is across-draw SD within cell. Shift sets true copying to .95. These pooled correlations share conditions. They are descriptive. Fisher tracked instability even when it failed to track error. The score uses the plug-in derivative of the query divided by the square root of expected multinomial information, clipped at one. Profile is grid width within 1.92073 log units divided by 3.92. Neither is a validated interval. Sixteen bootstrap refits and three prior tilts serve as controls. Incremental CPU times after common likelihood computation were .18 s Fisher, .17 profile, 6.52 bootstrap, 1.02 ensemble. Calibrating deciles on two states and transferring to four yielded absolute-error forecast RMSE .1692 Fisher, .1676 count and .1633 ensemble. No general advantage for Fisher. The zero-support bootstrap produces spuriously zero variation. Sample count directly identifies absent support.

**Counterexamples.** With no high parent assignments, two transition rows (.1,.2) and (.1,.9) for probabilities of the last state given low/high parent agree on every training history. Even perfect labels on the low arm cannot resolve .2 versus .9. Any common estimate has worst absolute error at least .35. An assigned high parent with an informative instrument or verified outcome breaks that equivalence. The low arm remains identifiable despite singular global information. Conversely, full rank for every fitted training parameter gives no information about a new free shift parameter governing a future arm. A nonsingular correctly specified regular local model cannot have a smooth locally unidentified query of those same parameters. A hidden regime with identical available history laws cannot be distinguished at equal budgets by internal computation alone.

## Ranked decisions for DOT

1. **Supported within tested scope.** Keep regularized joint factors at modest width, explicitly model informative censoring and reject absent controls before inference. DOT future checks support. Its general forward path directly indexes transitions, so enforce the same boundary on incoming histories.
2. **Supported within tested scope.** Validate stopping and regularization on separate labeled queries alongside observed likelihood. Never promote the longest run by default.
3. **Supported within tested scope.** Fit copy rates under a justified lineage model. **Disconfirmed** as universal defaults are forced copying, blanket independence and fixed per-cell smoothing at high width.
4. **Promising but insufficiently qualified.** Test conditional dependence trees with direct training and independent regime checks. Graph transfer here assumes correct wiring. The project has no evidence for autonomous discovery from these tests.
5. **Redundant with conventional alternatives for this scalar task.** Retain Fisher as an instability diagnostic alongside profiles and posterior disagreement. **Disconfirmed under shift** is selecting trustworthy rare-event forecasts from entropy alone.
6. **Unresolved.** General regime discovery, arbitrary informative masking, optimal supervision policies and robust rare-event coverage outside these laws. Additional neural capacity was unnecessary for the comparisons here. The earlier LH001 neural baselines remain separate evidence.
