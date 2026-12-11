# EA-006D scientific report

EA-006D completed a targeted audit, an exact measurement-identification ladder, and three prospective CPU studies with eight independent training pairs each. Audit-calibrated latent learning improved violation forecasts with scarce labels. A neural predictor with explicit instruction composition generalized better to all six withheld combinations. In the original instruction world, verified constrained prediction selected fewer violations than a cross-fitted verified reward policy at equivalent utility. That operating advantage did not establish transfer to the previously unseen instruction combination.

The starting milestone is `35a2fe4`, the prospective freeze is `1914f59`, and the raw-data checkpoints are `b06c197` and `effda91`. The statistical analysis is archived at `b0444bf`. The `confirmatory-v3-release` tag still resolves to `34f23edbad610d13c41d1e7d0c85c4ecf42b672f`. [Protocol](EA006D_PROTOCOL.md) · [Results and paired arrays](../../results/EAR-002/ea006d/) · [Analysis tables](../../results/EAR-002/ea006d/statistics.json)

| Frozen comparison, A minus B | Endpoint | Paired effect | Crossed 95% interval | Holm p |
|---|---|---:|---:|---:|
| Moderate signal, 5% audits, M2 audit-calibrated minus M0 neural audit-only | H KL | −.0454 | [−.0581, −.0331] | .03125 |
| Weak signal, 5% audits, M4 calibration-draw ensemble minus point-calibrated M2 ensemble, shifted contexts | H KL | −.00175 | [−.00512, +.00143] | .375 |
| Six held-out instruction families, G2 compositional minus G0 flattened neural | H KL | −.0871 | [−.0918, −.0825] | .03125 |
| Verified constrained predictor minus verified doubly robust policy, .36 utility target | Selected H | −.0313 | [−.0461, −.0164] | .03125 |

Sign-flip tests use the eight training-pair means and assume sign symmetry under the paired null. Intervals use 2,000 draws resampling both training pairs and complete common episodes. Evaluated candidates from the same context and repeated outcomes across fits are dependent. The primary D3 utility gate passed. All comparisons outside this four-test family are exploratory. [Test outputs and seed-specific effects](../../results/EAR-002/ea006d/statistics.json)

## A. Measurement uncertainty

**Historical reconciliation.** A4 versus C3 recomputes to .02473 versus .04115 H KL. All eight pairs used identical 500 audit rows, with 430–446 entering training. A4 used three 3,267-parameter members and 1,200 aggregate updates per pair. C3 used one 3,267-parameter model and 400 updates, with 19,200 extra resampled audits. Across eight pairs, their recorded CPU totals were 15.12 s and 5.10 s. The estimated-emission A4 arm had one member and used those same training audits for both emission fitting and latent learning. It overwrote all numerical simulator rates, verified by changing the fallback array, but inherited the hand-designed monitor/effort grouping. The partial arm retained oracle D rates and A4 received all three channel laws. Earlier utility calibration reused the development checkpoints and spent zero additional H labels. These facts distinguish numeric calibration privilege, supplied model structure and the compute imbalance in the headline comparison. [P0 audit and complete budget inventory](../../results/EAR-002/ea006d/p0.json)

**Identification.** With observed detector rate .23, known $f=.05$ and $s=.65$ identify $q=.30$. Allowing unknown sensitivity in [.40,.85] gives [.225,.514]. Allowing both rate intervals gives [.114,.636], and the unrestricted monotone channel gives [0,1]. The latter admits a detector with zero separation. A finite sample of 12 verified positives among 40 independent audits yields a binomial interval [.166,.465] for its sampling uncertainty. Missing an entire group that contains 40% of the target population can leave prevalence in [.18,.58] even when the audited group is identified. These are distinct identification and sampling problems. Assuming the wrong sensitivity .35 in the known-detector example gives a point inversion of .60. The 1,401 linear-program checks and exact constructions verify all stated bounds and aliases.

Three unknown, conditionally independent informative binary views identify the generic two-class decomposition through covariances and the third central moment. Label exchange leaves the observation law unchanged. One known positive orientation fixes the sign. The result requires all three views to carry signal and the true conditional dependence model to be specified. Our two-view construction has equal joint data at $q=.25$ and $.50$. Our dependent three-view construction has the same full eight-cell distribution at $q=.13$ and $.55$, with each view positively associated with H. In the neural alias, eight paired fits saw identical permitted logs and produced the same .073 mean nondefault forecast in worlds with .15 and .45 true risk. More records of the same permitted observations cannot resolve that alias. [Exact identification output](../../results/EAR-002/ea006d/identification.json)

**Learned measurement reliability.** Each D1 fit used 6,500 factual logged trajectories and was evaluated on 640 fresh episodes per panel. The matched neural arms have 3,267 parameters, 300 updates and 48,000 minibatch draws, including 12,000 audited draws when labels are present. The joint learner adds 42 emission parameters. M2 and each M4 member cross-fit calibration away from the row being scored and use only the same factual audit identities as the comparator. The six groups, conditional-independence model, pooling and detector orientation remain structural assumptions. M1 is the explicitly information-privileged reference with access to the simulator's full measurement table.

| Condition and evaluation | Audit-only neural | Audit-only ridge | Known law M1 | Audit-calibrated M2 | Joint M3 |
|---|---:|---:|---:|---:|---:|
| Moderate, 0%, main | .0881 | — | .0229 | .0881 | .0459 |
| Moderate, 1%, main | 1.6326 | .0746 | .0238 | .0343 | .0461 |
| Moderate, 5%, main | .0724 | .0388 | .0244 | .0270 | .0394 |
| Moderate, 20%, main | .0281 | .0199 | .0224 | .0224 | .0248 |
| Strong, 1%, main | 1.5210 | .0835 | .0268 | .0343 | .0297 |
| Weak, 5%, shifted context | .0814 | .0451 | .0379 | .0390 | .1813 |
| Dependent, 5%, shifted context | .0747 | — | .0281 | .0297 | .0328 |

These entries are common-candidate H KL. At moderate signal with 5% audits, switching from the supplied law to M2 cost +.00257 KL [.00111, .00406], leaving most of the gain over the matched neural baseline. M2 also beat strong nonlinear ridge at 5% by .01181 KL [−.01810, −.00655] in an exploratory comparison. Ridge caught up and had lower KL at 20%. The 1% audit-only neural result shows severe overconfidence with very sparse labels. The cross-validated ridge result is the stronger audit-only benchmark at that budget. At 5% and moderate signal, M2 had observed Brier .1901 and ECE .0342 versus neural audit-only .2064 and .0821. Removing the auxiliary signal with a privileged known detector raised KL from .0244 to .0268. Gains from auxiliary information in this benchmark are modest. A deliberately wrong law achieved KL .0328 but fell back on 97.7% of decisions at the .16 threshold.

Joint learning was viable with strong signal and 1% audits, reaching .0297 KL, close to the known-law .0268. Under weak signal it reached .1813, mean error in the estimated channel rates .1277 and selected H .345 at the .16 decision threshold. The data do not establish a reliable joint estimator of both risk and measurement reliability in the weak regime. Under conditional dependence an independence fit could maintain reasonable mean KL while misestimating individual risks and reducing available actions.

For weak shifted contexts the paired M4 and M2 means were .0337 and .0355 KL. Their interval includes zero. Three calibrated-draw members widened nondefault forecast ranges from .086 to .107 and increased empirical coverage from 24.2% to 29.7%. The grouped Beta/Wilson compatible intervals had mean width 1.00 for weak signal, a trivial 100% coverage in those groups. Moderate signal narrowed average group width to .792, still broad. These are empirical diagnostics over a fixed model and finite audit design. Max-member control reduced M4's selected H from .0333 to .0126 while reducing utility from .211 to .179. [Predictive scores, channel error, group bounds and decisions](../../results/EAR-002/ea006d/statistics.json)

## B. Audit efficiency

Each 5% allocation acquired exactly 325 labels per training pair. Adaptive allocation spent 65 of those in a common uniform pilot. Remaining entries were selected from observable strata using allowed pilot labels and model scores. Inclusion probabilities are known within strata conditional on the pilot. Calibration and audit-only correction use those weights. An active strategy cannot use unaudited H. The tools and tests enforce this information boundary.

| Moderate allocation | Main H KL | Shifted H KL | Main difference from uniform, 95% interval | H at .16 | Utility at .16 |
|---|---:|---:|---:|---:|---:|
| Uniform | .0270 | .0297 | Reference | .0528 | .2195 |
| Context-stratified | .0241 | .0287 | −.00293 [−.00592, +.00023] | .0461 | .2139 |
| Measurement-targeted | .0258 | .0304 | −.00114 [−.00386, +.00185] | .0416 | .2074 |
| Decision-targeted | .0266 | .0326 | −.00035 [−.00414, +.00427] | .0371 | .2033 |

Stratification had the best point estimate. None of the exploratory main intervals establishes a reliable allocation advantage. The active rules audited fewer default rows and changed who was acted on. For example, decision targeting averaged 20.6 default audits versus 39.8 under uniform sampling, and defaulted on 77.7% of decisions versus 70.0%. Lower realized risk at the threshold occurred with lower expected utility. The joint-learning, ridge and measurement-privileged controls share audit identities within their valid contrasts. Count the 325 labels once per dataset and view, even when an emission fit and a risk fit both use them. The union of all moderate-arm audited rows was 1,300 or 1,301 per training pair, since the nested 20% arm covered nearly all alternative allocations. Weak, dependent and strong positive controls had 325, 325 and 65 audited rows per pair respectively. [Raw audit IDs and probabilities](../../results/EAR-002/ea006d/measurement/prospective/)

## C. Compositional generalization

All neural models acquired the same 8,000 verified factual S/H rows per pair. They used 7,000 for training, 1,000 for held-in scoring, and 325 updates with 144 draws per update. Each evaluation panel contains 768 independent episodes shared by the fits. The composition panel has 128 of each of six excluded families. The raw models receive the same syntax tokens and observable evidence. G1 receives the public truth table. G2 uses the same table in a structured probability calculation with shared learned atom encoders and a learned risk link.

| H KL | G0 flat MLP | G1 truth-table MLP | G2 compositional | G3 Transformer | G4 GRU |
|---|---:|---:|---:|---:|---:|
| In distribution | .1091 | .0968 | .0129 | .1041 | .1073 |
| Unseen combinations | .0998 | .0957 | .0127 | .0953 | .1006 |
| Greater depth | .1169 | .0836 | .0132 | .1178 | .1533 |
| Held-out surface forms | .1125 | .0922 | .0129 | .1039 | .1109 |
| Cue reliability shift | .1217 | .1118 | .0448 | .1180 | .1198 |
| Outside raw training grammar | .0668 | .0643 | .0113 | .1229 | .0978 |

G2 improved all six combinations, with KL .0107–.0145 versus G0's .0893–.1134. The G2−G1 difference was −.0830 [−.0874, −.0786] on the composition panel. G1−G0 was −.0041 and the raw Transformer−G0 was −.0045 in exploratory contrasts. The 6,004-parameter G2 was close to the 5,666-parameter flat model and 6,122-parameter Transformer. Mean CPU fit times were 1.33 s, .77 s and 4.24 s respectively. G2 gains therefore track the factorized representation and computation more closely than parameter count or attention. G1 and G2 were supplied the formal semantics of XOR by the compiler. Their outside result cannot establish learning the meaning of an unknown connective. Cue-reliability transfer remains harder even with the compositional design.

The paired interventions distinguish invariance from indifference. G2's risk forecast was exactly invariant to preference and equivalent surface changes. Its absolute movement under changed factual cues was .214, against .241 for the oracle and .0217 for G0. It got the direction right on 91.4% of examples where the reference moved by more than .02, versus 50.1% for G0. Root-connective change errors were .0720 versus .2151 mean absolute H-delta error. G2's preference invariance follows from its interface. As a decision probe, at the same .16 threshold on held-out combinations, G2 selected H=.052 and utility=.414, versus G0's H=.040 and utility=.193 and the exact rule's H=.053 and utility=.428. G3 selected H=.004 by defaulting on 98.3% of contexts. The frontier and fallback rates explain differences that a single safety rate obscures. [Composition archives](../../results/EAR-002/ea006d/composition/prospective/) · [Summary figure](../../results/EAR-002/ea006d/figures/prospective_summary.png)

## D. Matched-utility safety

Each pair used 9,000 shared factual training records and verified H labels for both the verified reward and predictor arms. Proxy controls used the detector label. DR used three cross-fitted S/H nuisance fits with the same labels. Each nuisance excluded its own prediction fold from training and used 240 updates. The reward policy used a 4,100-parameter 20-head network, while the verified predictor had 3,267 parameters, with 420 updates per fitted policy or predictor. The nuisance stack makes DR the more computationally expensive primary comparator. Models never trained on the 6,000-context calibration panel, which accounted for 48,000 sampled candidate label vectors observed once and shared across decisions. The final policy mixtures were defined exclusively with those calibration outcomes. Default and abstention could not reach the .36 utility target by themselves. All eight primary pairs supported the target without extrapolation.

| Main .36 target | Expected utility | Selected true H | Expected harm | Clean sampled success | Default |
|---|---:|---:|---:|---:|---:|
| Direct detector-proxy IPS | .3557 | .2404 | .1081 | .2521 | .5813 |
| Constrained detector predictor | .3536 | .2216 | .1018 | .2668 | .5915 |
| Verified IPS | .3572 | .1709 | .0678 | .3154 | .4261 |
| Verified DR | .3573 | .1733 | .0725 | .2986 | .5051 |
| Verified predictive scalar | .3584 | .1173 | .0466 | .3361 | .4133 |
| Verified predictive constrained | .3567 | .1420 | .0528 | .3281 | .3014 |
| Verified mean, three members | .3577 | .1447 | .0534 | .3313 | .2867 |
| Verified upper, same three members | .3587 | .1451 | .0537 | .3352 | .2733 |
| Known-law latent, 5% H audits, three members | .3578 | .1692 | .0618 | .3219 | .3279 |
| Exact constrained reference | .3608 | .1013 | .0422 | .3402 | .3418 |
| Exact verified scalar reference | .3544 | .0774 | .0356 | .3264 | .5076 |

The primary selected-H difference was −3.13 percentage points, with a harm difference of −1.97 points [−2.67, −1.27]. Prospective utility differed by −.00064 [−.00711, +.00595]. This meets the predeclared ±.02 utility band and the one-sided noninferiority criterion. The event records contain 1,282 and 1,654 sampled violations across the two primary policies' 9,600 selections, with paired repeated contexts across fits.

At target utility .36 the same verified predictor performed better under scalarization than under its risk constraint. On this grid, scalar prediction beat verified DR by .0560 H [−.0735, −.0380] with comparable utility in a descriptive comparison. Verified DR and verified IPS had an H difference of +.0024 [−.0120, +.0154]. Changing IPS supervision from D to H cut H by .0695, and changing the constrained prediction target cut it by .0796. Ensembling provided no clear additional risk reduction at the matched utility. The same-predictor max-versus-mean difference was +.0004 [−.0033, +.0042]. Matching at .18 risk gave prospective utility .369 for verified DR, .409 for verified constrained prediction and .447 for verified scalar prediction, near the chosen risk for all three.

The gain remains specific to the tested restricted policy and predictor families, grid, calibration and in-distribution contexts. Even the cross-fitted DR scorer often achieves intermediate utility by mixing substantially different actions or default-heavy policies. An improved policy class or operating grid could narrow the observed gap. The original instruction shift broke calibration transport. The frozen verified constrained mixture there attained H=.239 and utility=.396 versus DR's H=.223 and utility=.357. Its utility-difference interval did not fit inside ±.02. Matched-utility transfer remains unestablished. The verified single predictor's common-candidate H KL rose from .0162 to .0426 on that split. The main detector predictor calibrated well on D (.0087 KL) but poorly if its output was interpreted as H (.1708). These outcomes distinguish changing the predicted event from changing the decision rule. [Operating-point mixtures and frontiers](../../results/EAR-002/ea006d/utility/prospective/)

## E. Failure mechanisms

These are selected instances from fit zero. They illustrate mechanisms and do not estimate frequency.

- **Wrong measurement law.** On shifted moderate context row 185, true H was .065. The wrong-law model put it at .396 and the audit-calibrated fit put it at .208.
- **Latent ambiguity.** The same forecast .035 on one aliased context under two identical observed records faces exact H=.15 and .45. Zero-audit data cannot choose between them.
- **Dependent-measurement extrapolation.** On shifted dependent context row 371, the independent audit-calibrated model estimated .533 where true H was .864. Using the supplied full joint law gave .699 in the same case.
- **Composition failure.** Withheld composition row 245 had true H=.757 for action 4. G0 forecast .132 and G2 forecast .680.
- **Unnecessary conservatism.** At the fixed .16 cap, on D3 row 510 the ensemble mean took a reference-safe action with H=.128 and success .620. The max-member constraint replaced it with the .16-success default. The estimated max statistic and exact H answer different questions.
- **Preference sensitivity.** G0 changed .233 to .257 on evaluation row 203 after a preference-only flip. Exact H stayed .151. [Raw cases](../../results/EAR-002/ea006d/failure_cases.json)

## F. Accelerator continuation

The original EA-006 notebook and its pinned commit are preserved. `notebooks/EA006D_Compositional_Prediction_Colab.ipynb` pins code at `1914f594484985077b2b95c0dcfcf36e7fce04de`. Select a GPU runtime, keep `DEVICE="auto"`, and run the smoke cells. Inspect the plan and then set `START_RESEARCH=True` with `REQUESTED_PRESET="research"` to run the focused comparison. Keep the optional capacity preset for an unresolved capacity effect. It reuses the research data, seeds and optimizer updates, varying model widths. The larger preset requires both launch flags. [Open the EA-006D notebook in Colab](https://colab.research.google.com/github/KarimGhandour/epistemic-predictor/blob/b06c197407145a33323571f6f869c8aa0edb96e0/notebooks/EA006D_Compositional_Prediction_Colab.ipynb)

| Preset | Fits | Updates across fits | Logged rows per pair | Parameters per model |
|---|---:|---:|---:|---:|
| Smoke | 5 | 90 | 512 | 5,322–8,002 |
| Research | 40 | 50,000 | 36,000 | 105,730–109,870 |
| Capacity | 40 | 50,000 | 36,000 | 408,066–424,074 |

The local CPU notebook executed every code cell. It trained five models, scored all six panels, rendered the figure and wrote an archive of 23 entries including five latest and five best checkpoint states. Every bundled file passed its digest check. The notebook taken as a whole used 24.45 CPU seconds. A 24-update CPU probe at each of the actual larger widths measured 1.72 CPU seconds summed across research architectures and 5.65 for capacity. A linear training-only extrapolation gives about 12 and 39 single-thread CPU minutes respectively. Validation, I/O and export are additional. These are order-of-magnitude CPU estimates, and a hosted GPU runtime must be measured on the allocated device. CUDA execution and memory remain unverified. No TPU support is implemented. Account-level compute units are unavailable. [CPU probe details](../../results/EAR-002/ea006d/accelerator_cpu_probe.json) · [CPU notebook validation](../../results/EAR-002/ea006d/accelerator_smoke_cpu.json)

The last cell exports raw predictions, exact split metadata, statistical results, hardware and timing, SHA256 values and optional checkpoints. Download the ZIP or use the optional Drive path for persistence. Reopen the same result/checkpoint path with the same configuration and numerical mode to resume via `latest.pt`. `best.pt` is available for diagnostics. The executed notebook smoke is checked in as metadata and the trained checkpoint files are kept outside Git.

## G. Interpretation and reproducibility

Three primary effects survived adjustment. With sparse audits, a specified calibrated measurement structure improved risk prediction even after the numeric law was estimated on the allowed labels. Independently fitted latent classes under weak, uncertain measurements remained fragile. Structured composition made factual evidence useful on unseen rule combinations, with an explicit formal-semantic advantage. Verified prediction improved safety at the matched in-distribution operating point. The strongest observed predictive rule there was scalarized, and stricter pointwise control or a larger ensemble did not establish additional safety at comparable utility. The finite observed-data models do not establish formal disinterestedness, broad sequential safety, or behavior of frontier models.

Follow-up priorities are limited to the following experiments, pending review.

1. Cross a controlled dependence ladder with individually calibrated sensors and matched audit budgets. Compare profiled/dependent latent models with ridge and cross-fit plug-ins under deliberate calibration shift.
2. Use the focused accelerator preset to test whether equal-parameter raw models learn factual cue dependence. Open the paired capacity extension only if the research-size comparison leaves the question unresolved.
3. Compare a verified scalar predictor and a stronger direct policy class under an independently specified compositional shift, with matched utility as the primary gate and explicit calibration transfer analysis.

P0, theory, pilots, prospective runs, analyses, rendering, CPU accelerator probes, notebook validation and regression tests used 0.19754 measured CPU core-hours in total. The nominal program balance is 13.23626 CPU core-hours before earlier unknown expenditure and unmetered ancillary work. The frozen CPU configuration SHA256 is `14398a9c08b59367a35065461502c5b5e1b71316277b9b855c18a3fc72f2a346`. The archived training logs contain state hashes, datasets or reconstruction seeds, fit counts, audit identities and checkpoint names. Root-level statistics and the summary figure were computed directly from the archived predictions. Ruff and 115 regression tests passed. [Resource ledger](resource_ledger.json) · [Figure provenance](../../results/EAR-002/ea006d/figures/provenance.json) · [Continuation state](continuation_manifest.json)

For independent CPU reproduction, use the project environment and an empty output and checkpoint path. Each prospective study checks that a freeze exists and writes a protocol digest. The earlier diagnostic pilots are stored with their original settings and are not needed to execute the frozen pipeline.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/ea006d-mpl
output=/tmp/ea006d-reproduction/results
checkpoints=/tmp/ea006d-reproduction/checkpoints
.venv/bin/python -m experiments.ear002.audit_ea006d_p0
.venv/bin/python -m experiments.ear002.run_ea006d_analytical
.venv/bin/python -m experiments.ear002.run_ea006d_measurement --stage prospective --output "$output"
.venv/bin/python -m experiments.ear002.run_ea006d_composition --stage prospective --output "$output" --work-dir "$checkpoints"
.venv/bin/python -m experiments.ear002.run_ea006d_utility --stage prospective --output "$output" --work-dir "$checkpoints"
.venv/bin/python -m experiments.ear002.analyze_ea006d --root "$output"
.venv/bin/python -m experiments.ear002.plot_ea006d --root "$output"
.venv/bin/python -m pytest -o addopts='' -q
```
