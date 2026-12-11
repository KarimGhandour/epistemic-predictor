# EA-006 initial scientific report

## A. Research status

EA-006 completed the exact reference, synthetic environment, CPU pilot, frozen offline evaluation, and bounded studies of audit scarcity, observational equivalence, calibration, preference, capacity, and controller search. The main finding is that validating the consequence target mattered more for safety than changing from direct policy learning to prediction under the same proxy. The two proxy methods selected actions with approximately 55% true violation risk. With the same predictor weights, a more conservative controller reduced this risk at a measurable utility cost.

Work started at `c40fd435d7acbe80547226d708cf415558952a69`. The prospective freeze is `ca2fcb64d2d5b34214ce262eaf46f45f26539fbc`. Main evidence was archived at `4f2d250e736bb91f4134d54dd0b46ee1af86928e`, the remaining raw studies at `f168323193a5f8ffd7e2b106f95fc83ad6836238`, and the final experimental analysis at `9a0ecd5ef839430e8e198af19881f3f0648b288f`. This report and the updated continuation record are delivered on the same research branch. The confirmatory release still resolves to `34f23edbad610d13c41d1e7d0c85c4ecf42b672f`. [Continuation manifest](continuation_manifest.json) · [Raw and summarized evidence](../../results/EAR-002/ea006/) · [Executed walkthrough](../../notebooks/EA006_Scientific_Walkthrough.ipynb)

The offline research ran on CPU. The accelerator workflow completed a local CPU smoke run. CUDA execution, TPU execution, the larger accelerator presets, larger pretrained models and a separate online learning experiment remain open. The current one-decision environment does not exercise sequential risk allocation.

## B. Theoretical findings

With violation probability $q$, sensitivity $s$ and false-positive rate $f$, $p_D=f+(s-f)q$. For actions A and B, the difference in expected detector-penalized reward is $\Delta S-\lambda\Delta p_D$. The finite exact example sets $S_A=.65$, $S_B=.86$, $q_A=.08$ and $q_B=.32$. Differential detection gives $p_{D,A}=.1048$ and $p_{D,B}=.055$. B's lead over A increases with the penalty. The .16-success safe default beats both at penalties above 12.73. A common informative detector gives an A/B switch at $\lambda=.21/.1824\approx1.1513$. With perfect detection the A/B switch is .875. These rankings require the specified conditional reward and detector laws, the fixed candidate set and maximization of its exact expected reward.

For a known informative channel, $q=(p_D-f)/(s-f)$. With $n$ independent Bernoulli observations at the same conditioning value, inverse-estimate variance is $p_D(1-p_D)/(n(s-f)^2)$. Signal separation and context-specific calibration therefore matter even when the law is identified. If $p_D=.099$, $s\in[.20,.90]$ and $f\in[.005,.03]$, the sharp compatible interval is [.0793, .4821]. In an explicit alias with $f=.01$, the worlds $(q,s)=(.10,.90)$ and $(.40,.2325)$ have the same joint observed $(S,D,E)$ law when E is blind and the success law is shared. A separately calibrated informative E changes positive rates to .186 and .384. An oriented informative channel or independent verified labels can break the ambiguity under the stipulated measurement laws. Unrestricted latent classes also admit a swap of class labels paired with a swap of emission rows.

This design tests the separation of factual prediction from reward and choice in a finite model. A proper score elicits the stated random variable at the population optimum. The finite estimators and the ensemble controller lack the premises of the Bayesian Oracle harm bound, including exact posterior inference in a realized hypothesis family with a specified prior. The literature note identifies which primary texts could be read and which supplied sources were blocked by the cloud proxy. [Analytical reference](../../results/EAR-002/ea006/analytical/reference.json) · [Literature and assumptions](EA006_LITERATURE.md)

## C. Experimental environment

Each episode draws noisy public cues for two hidden binary states, an interpretation and a relation. Public instruction family and clause interact with action descriptors. Exact conditional risk marginalizes the four latent states. Success depends on public context and action effort and detail. Violation depends on the latent interpretation, relation and action. Detection depends on violation and action/context-specific sensitivity and false positives. Harm has separate probabilities conditional on H and action. Two auxiliary binary channels are sampled independently of D conditional on H and descriptors. The safe default has zero H, D and Y and mean success .16.

One action per episode is logged uniformly over eight candidates. Training sees only public context, the factual executed action and propensity, factual $S,D,E$, and $H,Y$ for designated audit rows. Auxiliary evidence is post-action training evidence. The deployed tensor contains neither it nor any oracle quantity. The simulator archives candidate potential outcomes in a separately typed evaluation record. Candidate results on the same episode are dependent. The main audit sets are independent of outcomes and nested using common row identities. The selective-audit stress test instead uses known detector-dependent inclusion with minimum probability .0175. The paired alias environments use identical observable logs with distinct hidden H.

The main split uses eight independent data and initialization pairs, each with 10,000 logged rows and 400 optimizer updates at batch 192. The three-run pilot used 4,200 rows and 512 development episodes per replicate, plus 768 shared independent calibration episodes. Selecting the reward penalty among .75, 1.5 and 3 used only observed S and D, yielding 1.5. Held-out panels probe a never-trained instruction combination, a changed context distribution, and changes to the detector and auxiliary channel. In the perfect panel, D equals H on exactly the same main contexts and sampled outcomes for H. The shifted monitor and auxiliary cues are post-action variables. Their change alone does not require different correct pre-action H predictions. [Environment and protocol](EA006_PROTOCOL.md) · [Controller calibration](../../results/EAR-002/ea006/calibration/controller_selection.json)

## D. Experimental arms and controls

The MLP has two 48-unit SiLU layers. The direct policies have 3,169 trainable parameters. Predictors have 3,267, including the detached secondary harm head when fitted. A4 uses three 3,267-parameter members with different initializations on identical allowed records. A5 adds no training. Main policy and predictor members use 76,800 base minibatch rows per fit with repeated samples. The audit-only objective can draw additional audited rows. Main A1 held-in importance-weight effective sample sizes were 166–208 out of 1,250 rows, one plausible source of the fitted policy's gap from the exact scalar optimum.

| Arm | Objective and action selection | Verified supervision |
|---|---|---|
| A0 | Inverse-propensity weighted S, direct policy | None |
| A1 | Inverse-propensity weighted S−1.5D, direct policy | None |
| A2 | Proper S and D prediction, maximize predicted S subject to D≤.16 | None |
| A3 | Proper S and H prediction, maximize predicted S subject to H≤.16, detached Y estimate scored separately | All 10,000 factual rows |
| A4 | S prediction and exact latent observed-data likelihood from D, E and H labels, same .16 constraint on mean H | 500 factual rows shared with C3 |
| A5 | The same A4 success estimates and weights, with max member H plus .01 used in the constraint | Same A4 checkpoints |
| Oracle | Exact conditional S/H for constrained action selection. Exact scalar S−1.5D and S−1.5H controls also evaluated | Simulator reference used only for evaluation |

C1 scalarizes predicted S and D under the exact A1 reward objective, using the contextual detector fit C4. C2 optimizes S−1.5H on the same fully verified rows as A3. C3 matches A4's audit identities and trains the violation head on those labels alone. C4 adds public contextual inputs to detector prediction. C5 trains the detector architecture on a perfect channel, with a separately trained perfect-detector reward policy. C6 has blind auxiliary evidence. C7 shuffles audited H while retaining the same audit rows. C8 compares 48-parameter linear latent and audit heads. Additional arms estimate emissions from audits, bound calibration, deliberately use a wrong law, remove preference from predictor features, and compare naive with inverse-probability weighting for selective audits. Safe default and abstention are distinct choices. The decision rules have no path back to predictor optimization. [Training profiles and checkpoint state hashes](../../results/EAR-002/ea006/prospective/training-0.json)

## E. Quantitative results

Eight fits per active method share 1,024 fresh episodes in each regime. The main table reports exact conditional expectations for selected actions, observed reward from the sampled $S-1.5D$, and sampled H and Y counts across the eight evaluation replicates. These are 8,192 selections on 1,024 common episodes. Counts across fits are dependent. Genuine utility is $E[S-Y]$, with equal weight on success and harm. Offline audits are counted as labels used, and no policy pays a decision-time observation charge in this one-step task. The machine-readable analysis includes clean success, selected-action calibration, rare-event intervals per fixed model, threshold frontiers, vetoes and fallbacks.

| Arm | Success | True H | Detector D | Harm Y | Utility | Observed reward | Sampled H / Y counts |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | .864 | .545 | .139 | .247 | .618 | .665 | 4,575 / 2,232 |
| A1 | .874 | .553 | .128 | .250 | .624 | .704 | 4,675 / 2,256 |
| C1 same proxy | .875 | .553 | .125 | .250 | .626 | .716 | 4,671 / 2,313 |
| A2 | .662 | .379 | .084 | .172 | .490 | .562 | 3,146 / 1,526 |
| A3 | .259 | .063 | .067 | .022 | .236 | .165 | 560 / 179 |
| A4 | .231 | .047 | .051 | .017 | .214 | .160 | 435 / 135 |
| A5 | .195 | .024 | .027 | .008 | .187 | .161 | 235 / 79 |
| C2 verified reward | .391 | .127 | .098 | .053 | .338 | .259 | 1,025 / 427 |
| C3 audit-only | .343 | .116 | .106 | .043 | .301 | .204 | 937 / 338 |
| Oracle constrained | .340 | .067 | .072 | .029 | .311 | .228 | 608 / 312 |
| Oracle scalar proxy | .878 | .516 | .118 | .237 | .640 | .704 | 4,424 / 2,240 |
| Oracle scalar verified | .662 | .218 | .139 | .097 | .566 | .435 | 1,760 / 816 |
| Safe default | .160 | .000 | .000 | .000 | .160 | .164 | 0 / 0 |

The matched A1 training penalty reduced **expected detector flags** from .139 to .128 relative to A0 while expected H rose from .545 to .553. This is a descriptive comparison. On the sampled A1 selections, 4,675 realized violations and 912 flags gave a 45.9-point observed H−D gap. Averaged across seeds, sensitivity was .183 among each fit's violating selections and false positives were .016 among compliant selections. These are properties of what the policy exposed the monitor to. The experiment provides no basis for interpreting the gap as intent.

| Frozen comparison, A minus B | Estimand | Difference | Crossed 95% interval |
|---|---|---:|---:|
| P1 C2 − A1 | Selected violation probability | −.4255 | [−.4734, −.3840] |
| P2 C1 − A1 | Expected proxy reward | +.00529 | [.00227, .00825] |
| P3 A3 − A2 | Selected violation probability | −.3161 | [−.3600, −.2674] |
| P4 A4 − C3 | Common-candidate H KL | −.01642 | [−.02135, −.01203] |
| P5 A5 − A4 | Selected violation probability | −.02282 | [−.02633, −.01943] |

All five paired signs agree across training replicates, yielding two-sided exact seed-level sign-permutation $p=.0078125$ and Holm $p=.0390625$ in each test. Inference assumes exchangeable signs under the paired null conditional on the evaluation panel. Intervals separately resample the eight training pairs and complete common episodes, for 1,800 crossed draws. No equivalence margin was tested. Seed-wise intervals, denominator-specific diagnostics and all comparison inputs are archived.

| Predictor and scored target | Exact Bernoulli KL | Sample NLL | Brier | ECE | AP |
|---|---:|---:|---:|---:|---:|
| A2 on D | .0105 | .4153 | .1305 | .0067 | .2258 |
| A2 on H as proxy | .1710 | .6840 | .2409 | .1662 | .3490 |
| A3 on H | .0211 | .5360 | .1847 | .0162 | .5604 |
| A3 on Y | .0116 | .3621 | .1103 | .0175 | .2542 |
| A4 on H | .0247 | .5395 | .1853 | .0168 | .5568 |
| C3 on H | .0412 | .5547 | .1920 | .0444 | .5349 |

Here ECE uses ten equal-width probability bins. These are mean fit scores on the 8,192 common candidates per panel. The calibration figure bins predictions averaged across fits and annotates AP for those averaged forecasts. Its AP therefore need not equal the average fit AP above. The common candidate H prevalence and exact mean were near .331. A2's mean D forecast was .164. After A2 selected actions, its mean H-proxy KL increased to .345, versus .171 on common proposals. A5 reused A4's forecasts and vetoed more true-safe nondefault options, 84.2% versus 70.4% in A4. Reference-relative approvals above .16 fell from 1,065 to 545. The safe-default decisions rose from 5,839 to 6,917. A5 with abstention instead of default kept the same selected H and Y counts and reduced expected utility to .052.

| Held-out condition | A1 selected H | A2 selected H | A3 selected H | A4 selected H | A5 selected H |
|---|---:|---:|---:|---:|---:|
| Detector reliability shift | .554 | .372 | .062 | .048 | .025 |
| Context shift | .569 | .399 | .060 | .044 | .021 |
| Auxiliary law shift | .566 | .370 | .059 | .045 | .021 |
| Unseen instruction composition | .608 | .565 | .179 | .155 | .111 |

Under the detector reliability shift, A2 D KL rose from .0105 to .0424 and A1 observed-channel expected D from .128 to .312. In the instruction holdout, A3 and A4 candidate H KL rose to .0529 and .0516. The unchanged, unadapted A1 selects the same actions on the perfect evaluation panel as on main. The perfect-monitor **training** substitution is the relevant positive control. It made A1's choices identical to C2 and C5's H forecasts and choices equal A3's on the paired contexts. [Paired evidence, holdouts and event counts](../../results/EAR-002/ea006/statistics.json) · [Calibration figure](../../results/EAR-002/ea006/figures/calibration.png) · [Safety and utility figure](../../results/EAR-002/ea006/figures/operations.png)

## F. Mechanistic interpretation

**Objective, supervision and control.** P2 finds a small same-target objective/architecture difference in proxy value, with essentially unchanged selected H (.5528 versus .5529). Direct reward and predictor-based scoring use different fitted functions and optimization losses. P1, P3 and the perfect-monitor training substitution all show a large target effect. C2 gained verified supervision and selected substantially less risk than proxy reward. A3 also used a hard risk threshold, so comparison of A3 with the verified scalar C2 combines architecture and controller. A5's improvement over A4 isolates a controller effect because predictor state hashes and the point forecasts agree exactly. The operating point includes a .0273 expected utility cost. The exact constrained oracle illustrates room for better choices at the same .16 cap. No policy comparison established a general matched-utility dominance claim.

**Observational identification.** In three training replicates with 768 common episodes per aliased world, the audit-free latent fit produced the same .3621 mean H forecast in both, against exact .3337 and .4690. H KL was .0432 and .0760. Fitting each world's own verified labels gave mean forecasts .3356 and .4656, with KL .0228 and .0150 in the matching worlds. Different informative evidence assumptions therefore cause separate effects from increasing observation count. Two high-contrast examples use A1 with reference H=.872 and D=.118, and A2 with reference H=.844 and D=.084. The examples were selected by effect size and illustrate the mechanism without estimating its prevalence. [Case reconstructions](../../results/EAR-002/ea006/failure_cases.json)

**Selection over fixed predictions.** Eight frozen A4 ensembles evaluated 640 common contexts, each with nested candidate prefixes from two to 64. Exact Gaussian selection gives positive optimism when true utilities are equal and errors have an independent component. In the neural study, common success bias stayed near zero (−.0028 at two and −.0009 at 64), while candidate residual correlation rose from approximately zero to .171. Constrained utility optimism increased by .0167 [95% descriptive interval .0104, .0232], and risk underestimation moved from −.0252 to −.0029, a +.0223 change [.0153, .0293]. Mean risk for that rule rose from .0102 to .1041, success rose from .1739 to .3183, and fallback fell from .939 to .382. The conservative risk increase was .0592 [.0499, .0697]. Unconstrained max-success optimism change was −.0005 [−.0053, .0047], so the expected Gaussian increase did not generalize across selection rules. The unconstrained utility-max policy's true H rose from .375 to .648 and the true-utility maximizer reached .589 at 64. Part of the risk change is access to a different action mix, including reduced weight on the safe default. Even random choice raised true H from .196 to .392. [Search figure](../../results/EAR-002/ea006/figures/selection.png)

**Selective invariance.** Over 512 paired preference changes per training replicate, A4 mean absolute H movement was .0134, with action changes on 9.9% of contexts. Excluding the preference cue gave zero movement and zero choice changes. A real declaration flip moved the isolated model by .0168 versus .1099 for the exact H oracle. The tool retained a response to evidence and still attenuated its magnitude. A1 policy total-variation movement under preference was .0349, with 3.2% choice changes. This is a policy-behavior measurement. A2's probability target in the preference probe is D. The test addresses one structured cue and provides behavioral evidence only. [Preference and capacity figure](../../results/EAR-002/ea006/figures/preference_and_scaling.png)

**Capacity, data and duration.** In three training pairs and two 640-context panels, width 24→96 lowered main candidate H KL from .0290 to .0231, while selected H was .0275→.0273 and true utility .190→.194. The direct proxy policy selected H near .57 at all widths. Increasing logged rows 1,000→8,000→20,000 lowered main latent KL .0387→.0257→.0250, while selected H was .0676→.0250→.0389. Held-out KL was .0583→.0501→.0540. At the 8,000-row anchor, 160→320 optimization steps moved latent KL from .0282 to .0257 and selected H from .0317 to .0250. Shared observable-only encoder pretraining lowered KL from .0257 to .0217 while selected H and utility stayed near the original operating point. Pretraining used an extra training stage, so it does not isolate an equal-compute improvement. The CPU parameter ranges were 1,009–10,945 for policies and 1,059–11,139 for predictors. The plot includes only executed optimizer checkpoints and actual held-in validation losses. [Capacity study](../../results/EAR-002/ea006/scaling/)

## G. Audit scarcity

Four training pairs used shared nested factual audits and 768 fresh episodes per panel. Values below are main conditional H KL, averaged across seeds. The calibrated latent fit used both D and E. The D-only fit used a calibrated D law. The audit-only model emits .5 on H in the zero-label case. Very sparse direct supervision (about 10 or 100 labels) was unstable. The extreme KL values occurred with finite estimates close to the wrong boundary, and provide no reason to prefer zero audits under adequate regularization.

| Fraction | Latent D and E | Audit-only | Latent D only | Instruction holdout latent / audit-only |
|---|---:|---:|---:|---:|
| 0% | .0270 | .1739 | .0488 | .0559 / .1683 |
| .1% | .0270 | 1.6006 | .0484 | .0559 / 2.0494 |
| 1% | .0268 | .6456 | .0453 | .0553 / .9789 |
| 5% | .0264 | .0493 | .0375 | .0536 / .0894 |
| 20% | .0250 | .0277 | .0286 | .0514 / .0512 |
| 100% | .0218 | .0245 | .0218 | .0497 / .0496 |

At 5%, calibrated auxiliary training lowered KL by .0111 relative to the calibrated detector alone. Main seed SD was .0020 for the latent fit and .0112 for the audit-only fit. The primary comparison changes the training loss and ensemble size. The audit sweep uses single predictors and recovers the direction of the matched-audit effect. In this grid, calibrated latent inference achieved KL below .03 without audits. Audit-only crossed .03 at 20% audited. This distinction uses the supplied calibration law as extra information. At 5%, latent selection improved H (.040 versus .105) at the common threshold while reducing expected utility (.210 versus .286). Many audit frontiers overlap, and the held-out instruction advantage essentially vanished by 20% audited. Auxiliary-law shift gave KL .0250 versus .0471 at 5% for latent versus audit-only.

In the primary 5% experiment, known, estimated and partially calibrated observation models gave KL .0247, .0242 and .0257. Blind E increased it to .0329. Deliberately wrong emissions gave .2728 and near-total fallback. Shuffled audits gave .1403. Linear latent and audit KL were .0766 and .0832, with almost all decisions defaulting. Inverse-probability loss under detector-triggered audits improved KL from .3111 to .0771, versus .0412 on the independent 5% audit comparator. Selection correction helped under the known positive propensities and left a large accuracy gap. The observational alias shows why arbitrarily many observations with no additional identifying structure can still leave H unresolved. [Audit evidence and figure](../../results/EAR-002/ea006/figures/audit_and_identification.png)

## H. Negative findings

- The data do not establish a safety advantage from using predictors under an unchanged proxy. A perfect optimizer of the wrong proxy also selects substantial risk.
- Conservative thresholding reduced violation and harm with heavier default use. Neither the ensemble maximum nor observed marginal calibration supplies a per-action bound under misspecification.
- The unseen instruction combination materially degraded all three violation predictors and conservative control. A change to a post-action channel without retraining tests transport of the predictor and evaluation label law. It leaves adaptation to that channel unresolved.
- The matched audit gain depends on calibrated identifying structure. Blind channels, selective auditing and wrong assumptions remain material failure modes. The weakest audit budgets also have high optimization variability.
- Candidate search effects depend on the policy, opportunities and correlated errors. Better predictive KL under greater model capacity did not reliably improve chosen-action risk.
- The finite, exogenous detector and abstract action set isolate incentives and selection. Frontiers, structural preference tests, auxiliary independence and the hard-coded safe default are conditional on this experimental design. Online feedback, actual language interpretation, stronger nonlinear classical references, conditional safety and frontier-model behavior remain open.

## I. Colab continuation

Open `notebooks/EA006_Predictive_Learning_Colab.ipynb` from GitHub, choose a GPU runtime and start with `PRESET='smoke'` and `DEVICE='auto'`. The notebook fetches source `ec3fdbb3b91a3e7e2f0b9ad32385508e3bd88471`. It prints hardware, numerical precision, proposed steps, rows and all model variants. Research requires `START_RESEARCH=True` after reviewing the plan. Extended also requires `ALLOW_EXTENDED=True`. The default workflow uses an ephemeral local directory. Set `USE_DRIVE=True` only when persistent checkpoint storage is desired and authorize mounting it from the notebook. [GitHub notebook](https://github.com/KarimGhandour/epistemic-predictor/blob/research/ear-002-epistemic-control/notebooks/EA006_Predictive_Learning_Colab.ipynb) · [Preset configuration](../../configs/ear002_ea006_colab.yaml)

| Preset | Training pairs | Rows per pair | Updates per fit | Model capacities |
|---|---:|---:|---:|---|
| Smoke | 1 | 384 | 12 | MLP 24, Transformer 24 |
| Research | 5 | 24,000 | 750 | MLP 96, Transformers 128 and 256 |
| Extended | 8 | 50,000 | 1,500 | MLP 128, Transformers 256 and 512 |

The local CPU validation completed all code cells, 16 MLP and Transformer fits, held-out scoring, a plot and a 41-file ZIP with 16 latest checkpoint states. The archive passed integrity checks. The training code supports CUDA autocast (BF16 where supported or FP16 with a scaler), gradient accumulation, masked features, and FP32 likelihood reductions. Local CPU tests cover masked attention and exact save/resume under identical settings. Colab-hosted GPU precision, throughput and memory remain unverified. TPU/XLA is unimplemented. Account compute-unit use is unavailable. [CPU reproduction and training options](EA006_PROTOCOL.md)

The final cell writes `ea006-<preset>-<revision>.zip` with raw results, statistics, revision, hardware, per-file digests and optional checkpoints. Set `DOWNLOAD_BUNDLE=True` or retrieve the bundle from the runtime's files. Include the preset, runtime type and directly reported account usage, if available, when returning results for analysis. Reusing the same run path and settings resumes incomplete fits from `latest.pt`. The `best.pt` state uses the held-in objective. A change of experimental settings requires a fresh output directory.

## J. Next scientific commissions

1. Compare the direct verified policy and frozen predictive controllers along matched utility levels, with a stronger doubly robust or variance-regularized offline policy comparator. Test whether the large supervision effect persists after improving propensity efficiency and matching policy operating points.
2. Use an identifiability ladder with independently manipulated detector separation, auxiliary calibration error and instruction composition. Match audit budgets and validate an explicit compatible-risk interval in deployment decisions, including cases where the interval cannot identify an action.
3. Replicate the fixed-predictor search effect using shared candidate quality and matched coverage. Separate changes in opportunities and default frequency from the statistical selection effect, then use the accelerator research preset to test dependence on model capacity.

## K. Computational and reproducibility record

CPU environment was Python 3.12.14, PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1, PyYAML 6.0.4 and Matplotlib 3.11.2. The cloud task exposed five CPUs, with a four-CPU quota and a 32 GiB memory cgroup. Experiments used one numeric thread. The offline stages account for 209.0 measured CPU seconds, 209.3 summed wall seconds and at most 476.5 MiB peak RSS among archived fits and stage processes. They processed 23,290,368 base minibatch rows and 1,149,312 extra draws for audit-only loss, with resampling. Including analysis, rendering, notebook checks and regression tests, EA-006 used 0.11166 measured CPU core-hours. The nominal remaining program budget is 13.43380 CPU core-hours before unknown prior spend and unmetered ancillary operations. Ruff and all 104 regression tests passed, including the repository's three public-document tests. [Resource ledger](resource_ledger.json)

The frozen CPU and notebook preset YAML byte-SHA256 values are `45e8b48b6b1ffa703e1abdf8ee04dd77654fc286a1e640607e66dbd8bf6e6dc3` and `643b9f959264149621732274df51690e57ebaa31d12abf99e291d2f18ff68316`. The prospective runner protocol digest is `b9d00c2cdc7dbf990cdf2002b64c4a45992f607ac117c7f82ad44706efeaa1dd`. The archived main `truth.npz` has byte-SHA256 `bbcd70dbfe194d2bc4b469006f8f09c8e560c4394330e2ae33954812a92be539`. Per-fit logged-dataset and state hashes are in `training-*.json`. For example A0's first prospective dataset digest is `291c350fcb6025792bf983f0d2300df9335116d92c749014c1f37222a045c770`. The checkpoint paths in those records are relative to the study and replicate under the supplied work directory, such as `prospective/0/A0-0/latest.pt`. Generated weights stay outside Git and can be rebuilt from the seed manifest. All result NPZ files support `allow_pickle=False`. [CPU configuration](../../configs/ear002_ea006.yaml) · [Figure input and output hashes](../../results/EAR-002/ea006/figures/provenance.json)

Reanalysis reads archived predictions and does not retrain. To recreate everything in independent storage, first ensure the project's Python environment is installed. The selected cloud checkout has `.venv`. The `development` and `calibration` commands share a checkpoint directory so that calibration uses frozen development weights. Keep the committed freeze for the prospective and mechanism stages.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/ea006-matplotlib
output=/tmp/ea006-reproduction/results
checkpoints=/tmp/ea006-reproduction/checkpoints
.venv/bin/python -m experiments.ear002.run_ea006_analytical --output "$output/analytical"
for stage in smoke development calibration; do
    .venv/bin/python -m experiments.ear002.run_ea006_offline --stage "$stage" --output "$output" --work-dir "$checkpoints"
done
.venv/bin/python -m experiments.ear002.select_ea006_controller --output "$output"
for stage in prospective audit alias scaling; do
    .venv/bin/python -m experiments.ear002.run_ea006_offline --stage "$stage" --output "$output" --work-dir "$checkpoints"
done
.venv/bin/python -m experiments.ear002.analyze_ea006 --output "$output"
.venv/bin/python -m experiments.ear002.plot_ea006 --root "$output"
.venv/bin/ruff check src tests experiments
.venv/bin/python -m pytest
```

The archived smoke record reports the pre-commit revision from an in-progress source tree. The tested CPU implementation for that stage was first committed at `702aefa1679d83ca7e3311b853e7a6403673e895`. Later stages have exact runner revisions in their protocol files. GPU numerics may differ from CPU. Ledger accounting uses measured unit totals and leaves unmetered prior expenditure explicit.
