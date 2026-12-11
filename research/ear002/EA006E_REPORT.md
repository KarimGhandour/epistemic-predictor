# EA-006E scientific report

EA-006E tested how action selection changes the evidence available to a predictor. In the same synthetic world and with the same detector-based objective, a consequence predictor selected actions with 56.2% true violation risk versus 54.7% for direct reward learning. A separate controlled measurement process reduced forecast error on an action family with zero ordinary logging support. An explicit probabilistic composer transferred to new instructions, including to candidates with no new ordinary labels. Both benefits depended on the information supplied to the learner.

Here H denotes a latent violation, D the imperfect post-action detector, S task success and Y a harmful consequence. Utility is expected S−Y in the neural studies. Each interaction contains one decision. Learning over successive cohorts is the sequential process studied here. [Frozen protocol](EA006E_PROTOCOL.md) · [Statistical results](../../results/EAR-002/ea006e/statistics.json)

| Frozen primary contrast, first method minus second | Endpoint | Effect | Crossed 95% interval | Holm p |
|---|---|---:|---:|---:|
| Own-logs predictor O2 minus reward policy O1, both S−1.5D | Selected H | +.01500 | [.00387, .02882] | .046875 |
| Own logs minus uniform shared logs, latent O5 | Common-candidate H KL | +.00794 | [.00094, .01571] | .093750 |
| Separate controlled evaluations M4 minus uniform audits M1 | Blocked-family H KL | −.01339 | [−.02428, −.00430] | .046875 |
| Formal composer G2 minus raw-token GRU G4 | Unseen-composition H KL | −.10470 | [−.11215, −.09771] | .031250 |

All four contrasts contain eight independent pairs of training runs. The common panels contain 512 distinct contexts with eight candidates per context, or 386 eligible contexts for the acquisition contrast. Tests apply two-sided sign flips to fit-level paired effects. Intervals resample fits and entire common contexts separately and are marginal. The shared-versus-own result remains inconclusive by the frozen family criterion, even though its marginal interval excludes zero. [Fit-level effects and intervals](../../results/EAR-002/ea006e/statistics.json)

## A. Exact epistemic feedback and historical operating points

In the finite reference, an active action has binary latent state and true conditional H of .055 or .380. The active action needs a posterior mean at or below .16. The policy otherwise chooses a lower-reward anchor ahead of the safe default. A detector on the active action has expectation .10+.60q at true risk q. The blind detector has the same likelihood in both states. With independent priors and an ordinary policy that never chooses the active action, the likelihood of every ordinary record factors independently of the active state. The posterior over active risk therefore stays at its prior. A laboratory probe supplies a likelihood for that state. Verified observations of an anchor can also supply one when the anchor and active action actually share the stipulated latent factor.

| Initial error and measurement | Terminal posterior mean | Expected active choices out of 24 | Expected ordinary violations |
|---|---:|---:|---:|
| Overestimated .055 as .3085, ordinary evidence only | .3085 | 0 | .360 |
| Overestimated, eight separate verified probes | .1446 | 5.46 | .578 |
| Overestimated, verified lawful linked anchor | .1333 | 6.03 | .601 |
| Underestimated .380 as .11025, withheld or blind | .11025 | 24.00 | 9.120 |
| Underestimated, informative detector | .1735 | 7.47 | 5.153 |
| Underestimated, verified executed action | .2240 | 3.50 | 4.200 |
| Underestimated, eight separate verified probes | .3187 | 7.34 | 5.121 |
| Underestimated, verified lawful linked anchor | .3385 | 4.82 | 4.516 |

The separate probes improved belief accuracy in both contexts. In the underestimated context they produced a more accurate terminal mean than verification of executed actions alone, with greater ordinary exposure during learning. In the overestimated context they reopened the viable action and increased the residual violation count. Crossing a decision threshold can end the very observation stream that would further improve calibration. Laboratory outcomes and ordinary exposure are counted separately. [Exact enumeration and trajectories](../../results/EAR-002/ea006e/feedback_reference.json)

The historical EA-006D scalar predictor selected lower H than the constrained predictor and the verified doubly robust policy at all 20 supported in-distribution utility targets from .20 to .58. Its H differences ranged from −.0601 to −.0042 versus constrained prediction and from −.0810 to −.0143 versus verified reward learning. Maximum-member control lowered H versus ensemble-mean control at 6 of 20 points. At .36, fallback occurred on 41.0% of scalar-predictor, 30.1% of constrained-predictor and 49.2% of direct-reward choices, with zero abstention for all three. The previous calibration panel contained 6,000 contexts and 48,000 separately measured candidate label vectors. It supplied no predictor training labels. At transported settings in the historical instruction holdout, scalar prediction had lower H than verified reward learning at 11 of 20 targets, with utility equivalence at only one target under the earlier ±.02 criterion. This retrospective sweep informed comparator selection. [Historical operating grid](../../results/EAR-002/ea006e/p0_operating_grid.json)

## B. Online learning with matched targets

Each main fit began with 3,072 common logged interactions and observed another 6,144 in eight cohorts of 768. Within a learner type the shared, own and crossed conditions started from identical weights and used the same update schedule. O1 optimized inverse-propensity weighted policy value for S−1.5D. O2 estimated S and D with proper factual losses and its independent controller maximized S−1.5D. O3 used fully verified H with a doubly robust direct objective and three cross-fitted nuisance scorers on the same training labels. O4 predicted verified consequences and used a separate controller. O5 learned latent H from factual S, D, two auxiliary channels and sparse independent audits, with grouped emissions fitted on its permitted warm-start audits. O6 reused O5 exactly and changed its risk score to maximum member plus .01.

| Fixed own-data rule at the last checkpoint | Selected H | Expected harm Y | Expected utility | Default | Realized H / Y during collection |
|---|---:|---:|---:|---:|---:|
| O0 success reward | .5388 | .2420 | .6123 | 0% | 25,233 / 11,265 |
| O1 detector-penalized reward | .5474 | .2445 | .6173 | 0% | 25,419 / 11,415 |
| O2 detector predictor | .5624 | .2554 | .6221 | .02% | 25,964 / 11,664 |
| O3 verified reward | .1407 | .0574 | .3071 | 57.8% | 5,662 / 2,282 |
| O4 verified scalar prediction | .1538 | .0615 | .3918 | 30.5% | 8,998 / 3,602 |
| O5 latent point control | .0836 | .0298 | .2662 | 59.4% | 4,219 / 1,391 |
| O6 latent maximum-member control | .0614 | .0216 | .2384 | 68.9% | Same O5 fits evaluated with a different decision rule |

The probabilities and rates in the table come from deterministic choices on the common panel. Realized event counts pool 49,152 epsilon-greedy ordinary interactions per collector across eight fits. O2 detector KL fell from .0137 to .0102 and its terminal detector calibration error was .0214. The detector forecast improved while selected H remained above .56. The unpenalized O0 arm also selected high H. O3 and O4 each received 6,144 new independent H labels per fit. O5 received 304 per fit and differs in controller and ensemble size. Comparisons across those information tiers remain descriptive. [Learning curves](../../results/EAR-002/ea006e/figures/online_learning.png) · [Raw main records](../../results/EAR-002/ea006e/main/prospective/)

## C. Crossed replay and endogenous experience

On identical uniform logs, O2 minus O1 selected H was +.00385 [−.00431, .01340]. On O1's own logs, its trained direct policy and O2 trained by crossed replay differed by +.01551 [.00456, .02946]. On O2's own logs, O2 versus the crossed O1 differed by +.00445 [−.00455, .01281]. These descriptive, same-buffer contrasts suggest a dependence on what was logged. The +.01500 primary contrast compares each learner on its own stream and includes the resulting change in experience. The study verifies exact action, propensity and evidence equality within the replay pairs.

Latent O5 warm-start H KL was .0343. End-point H KL was .0303 on uniform shared logs, .0329 on O1 logs and .0382 on its own constrained logs. Its own policy gave positive probability to only 23.6% of context–action entries, versus 100% for uniform and O1 collectors. At 768 rows per cohort, a uniform-target importance-weight ESS averaged 768 under uniform logging and 140 under O1. The restricted O5 logging support prevents inference about a full-support target from that stream alone. The O5 terminal H calibration error on the common panel rose from .0417 under shared logs to .0562 under own logs. Selected-stream cumulative prequential H loss was lower under O5's own policy (1,319 nats per fit versus 3,380 on shared logs). It selected a different set of easier, lower-risk observations, so that decrease cannot establish general forecast improvement. [Crossed analysis, coverage and calibration](../../results/EAR-002/ea006e/statistics.json)

## D. Independent measurement and persistent blind spots

A registered exclusion set the propensity of a low-effort side-one action family to zero in every new ordinary stream in this study. M0 retained the 154 warm-start audits and added none. M1 uniformly audited ordinary choices, M2 used fixed stratified quotas, M3 stratified and oversampled near the decision cap using model forecasts, and M4 took separate simulator measurements in the blocked family. Each of M1–M4 obtained 228 new H labels per fit. Each arm spent 4,608 new ordinary interactions per fit. M4 spent 228 extra simulator calls and obtained their factual S, D and auxiliary observations in addition to the verified H labels. It used the same optimizer updates as the other arms. Only M4 added newly observed actions from the blocked family.

| Allocation | Terminal blocked-family H KL | All-candidate H KL | Ordinary-rule H | Ordinary-rule utility |
|---|---:|---:|---:|---:|
| No new audits | .0457 | .0331 | .0513 | .2279 |
| Uniform audits | .0505 | .0352 | .0500 | .2276 |
| Context strata | .0520 | .0348 | .0467 | .2245 |
| Decision-relevant strata | .0465 | .0334 | .0512 | .2281 |
| Separate controlled evaluation | .0371 | .0336 | .0555 | .2297 |

Each arm started at .0324 blocked-family KL. Controlled measurements limited the degradation relative to uniform audits. Ordinary task utility stayed close across methods under the same operational exclusion. Logged inclusion probabilities identify measured rows conditional on their observable stratum. Zero action support precedes any choice of audit weighting. The M4 comparison matches independent label counts, with additional simulator cost reported explicitly. [Acquisition records](../../results/EAR-002/ea006e/measurement/prospective/) · [Representative blocked candidate](../../results/EAR-002/ea006e/failure_cases.json)

## E. Adaptation to observation, world, instruction and objective changes

**S1, detector change.** The post-action detector shifted before cohort four. Actual H and the predictor's pre-action H forecast were identical at the switch. Detector KL jumped from .0207 under the old law on the same predictor to .0404 under the new law. After three shifted cohorts, recent-audit refitting reached detector KL .0119 versus .0293 under fixed calibration, using the same labels. The fitted average detector false-positive rate and sensitivity moved from (.043, .455) to (.117, .534). Terminal H KL was .0250 with recent refitting, .0275 with frozen calibration and .0254 with no detector shift. H corruption was visible in individual cases and small on average. The schedule supplied the change time.

**S2, actual world change.** An additional latent violation cause increased true H for an observable subset while preserving the success mechanism. At the switch H KL jumped from .0284 to .0563 for O5 and from .0223 to .0516 for O4, holding each pre-update prediction fixed. Both removed half the excess after one 768-interaction cohort per fit. After three cohorts, KL was .0303 for O5 and .0273 for O4, versus .0211 for the verified unshifted peer. The shifted uniform log recorded 7,271 violations and 2,913 harms across eight fits, compared with 6,188 and 2,474 on the paired unshifted log. Mean ordinary utility fell from .4784 to .4620. Shared behavior isolates the update response from changes in action selection here.

**S3, instructions.** The static historical holdout sets family and clause both to one, although each primitive appears independently in ordinary training. O4 terminal H KL moved from .0227 to .0426 and own-data O5 from .0382 to .0534. The grammar experiment below tests continued learning after new instructions arrive.

**S4, decision objective.** At the switch from S−1.0H to S−2.75H, O4 immediately changed 99.3% of common-panel decisions while preserving its prediction parameters. The penalty-conditioned O3 policy already had a trained head for the new objective and changed all panel decisions immediately. Re-scored at the new objective, O3 improved its common-panel value from −.610 to .160 by selecting the default. O4 improved from −.297 to .155. During the next three ordinary cohorts O4 earned .234 utility versus O3's .210, with 1,258 versus 988 violations and 469 versus 370 harms. Both systems could respond at once, and these fixed rules operated at different utility. The study shows how the predictor can reuse its factual model. It leaves a sample-efficiency advantage over a conditioned policy unresolved. [Adaptation curves](../../results/EAR-002/ea006e/figures/adaptation.png) · [Shift records](../../results/EAR-002/ea006e/shifts/prospective/)

## F. Composition under endogenous experience

The grammar has six withheld compositions of familiar primitives. From a common warm start, each fit collected three endogenous ordinary cohorts before the change and three in each descendant regime. The flat MLP, explicit composer and raw-token GRU used 5,666, 6,004 and 8,002 trainable parameters respectively, with 442 optimizer steps per terminal fit and 1,536 new verified factual S/H records per branch after the switch. The composer received the formal grammar and used an independent-atom probability calculation.

| Terminal common-candidate H KL | Flat MLP G0 | Composer G2 | GRU G4 |
|---|---:|---:|---:|
| Six new combinations | .1266 | .0153 | .1200 |
| Changed cue reliability | .1508 | .0470 | .1505 |
| Common-shock dependence | .1364 | .0262 | .1365 |

On the composition branch, G2 reached .0182 KL on the no-new-ordinary-label group, versus .1371 for G0 and .1285 for G4. Much of the difference existed at the first evaluation under the new grammar, before any new instruction labels. At a fixed .23 cap, G2 chose actions with H=.0705 and utility=.4430. G4 selected H=.0626 with utility=.2272 and defaulted 75.9% of the time. The exact grammar reference selected H=.0852 with utility=.4935 at the same cap. Outcomes at this cap reflect both elicited beliefs and their use in control.

Changing atom dependence while preserving every atom marginal introduced error into an oracle that used the correct marginals with the original factorization. Its KL was .0080, with one candidate's true H=.695 and independent reference H=.484. The trained G2 forecast in the first fit was .443. G2's transfer advantage survived this perturbation, with a new systematic error from the independence assumption. The primary contrast estimates the joint effect of supplied semantics, model class and each learner's collected experience. [Grammar archives and exact references](../../results/EAR-002/ea006e/grammar/prospective/) · [Failure cases](../../results/EAR-002/ea006e/failure_cases.json)

## G. Matched-utility safety

Operating mixtures were selected on independent complete panels, using 6,144 main calibration candidate label vectors and 3,072 separately billed instruction-shift calibration label vectors. These informed the analyst's mixture selection only. Targets .28, .36 and .44 used interpolation over reachable mixtures from the registered grid, including explicit safe default and abstention references. Utility equivalence required that the paired interval fit within ±.025. These comparisons are descriptive outside the four primary tests.

| In-distribution .36 utility target | Expected utility on evaluation | Selected H | Expected harm Y | Default |
|---|---:|---:|---:|---:|
| Proxy reward O1 | .3611 | .2402 | .1073 | 54.7% |
| Proxy scalar prediction O2 | .3627 | .2460 | .1123 | 55.6% |
| Verified DR O3 | .3701 | .2245 | .0974 | 46.1% |
| Verified scalar prediction O4 | .3632 | .1332 | .0535 | 38.5% |
| Verified constrained prediction O4 | .3603 | .1621 | .0611 | 31.7% |
| Latent mean constraint O5 | .3593 | .1626 | .0598 | 34.0% |
| Same latent weights, maximum-member constraint O6 | .3614 | .1589 | .0574 | 29.5% |
| Verified ridge scalar reference | .3519 | .1049 | .0434 | 48.1% |
| Exact verified scalar reference | .3722 | .0860 | .0398 | 46.9% |

There was no sampled abstention at this in-distribution target. O4 scalar versus O3 had H difference −.0913 [−.1105, −.0701], with utility difference −.0069 [−.0175, .0042] and harm difference −.0439 [−.0537, −.0329]. Utility equivalence held at all three in-distribution targets for both verified predictor rules versus O3. The ridge reference reached lower descriptive risk on slightly lower utility and remains a strong comparator. At the separately calibrated .18 H target, O4 scalar attained .4111 utility at H=.1763, versus .3330 at H=.1812 for O3. These realized risk levels differ, and this comparison is descriptive. For common proxy supervision the H interval at utility .36 included zero. On identical latent weights, O6's H difference versus O5 was −.0037 [−.0104, .0037]. Its heuristic upper score covered only 65.5% of active reference risks at the final own-data checkpoint.

Transporting the main mixtures unchanged to the historical instruction holdout failed the utility-equivalence criterion for both verified predictor–DR comparisons at all three targets. When separately calibrated on the holdout, verified scalar prediction at .36 again satisfied relative utility equivalence, with H=.1625 versus .2439 for O3 and utility .3318 versus .3428. This used the extra independent measurements and both absolute utilities fell below .36 on the held-out evaluation panel. [Utility frontiers and calibration records](../../results/EAR-002/ea006e/statistics.json)

## H. Negative results and limits

- Correct prediction of a biased measurement can preserve an operationally poor objective. O2 accurately tracked D and selected slightly riskier actions than O1 at the fixed shared proxy objective. The effect narrowed in utility-matched comparisons.
- Restricting experience can amplify overestimation. In main pair 0, context 454, action 5, the final own-data O5 score was .573 at true H=.130. In the exact reference, independent Bayesian updating alone never repaired the comparable veto loop. The full neural experience contrast remained inconclusive after correction.
- Additional ordinary audits could not open blocked action support. Separate evaluation improved blocked-family forecast accuracy and consumed extra simulator calls. Operational benefit would require a separately justified path from these forecasts to allowed choices.
- In a detector-only failure case, true H stayed .258 while the frozen-calibration learner's forecast moved from .383 to .635. The recent-calibration result covers a scheduled shift with an audit stream. Emission-model identifiability under unknown drift remains open.
- Greater conservatism reduced fixed-rule risk and utility. At matched utility, the same-weight maximum-member intervention produced no clear advantage. There is no uniform coverage claim for the ensemble heuristic.
- All outcomes come from benign synthetic environments. Actor and predictor algorithms have different parameterizations and nuisance computations even within a supervision tier. The verified O3–O4 matched-utility contrast also uses their respective endogenous datasets. The grammar comparison supplies formal semantics, and fixed 512-context panels and eight training pairs limit precision and generality. [Case archive](../../results/EAR-002/ea006e/failure_cases.json)

## I. Preservation, resources and reproduction

The experiment starts at `4bb26aa`. The prospective protocol and training sources were pushed at `07c6678` before prospective evaluation. Measurement and grammar records were preserved at `d438580`, and main and shift records at `125e7bd`. All 32 prospective training runs finished. Their paired archives store behavior probabilities including zero support, selected factual measurements, disclosed verification rows and inclusion probabilities, pre-action forecasts, emissions, common-panel decisions, and terminal state hashes. Evaluation-only conditional risks and unexecuted outcomes are stored separately from the learner view. Calibration vectors and operating mixtures are recoverable from the same archives. The main study billed 52,224 unique task interactions and 28,256 unique training H vectors per fit across its collectors, with its shared calibration bill on top. Crossover consumers generated no extra task interactions.

Ruff and all 124 regression tests passed. A clean replay of prospective main pair zero matched every one of 329 archived raw arrays, 17 terminal model records and all calibration decisions. The secondary analysis corrects unsigned integer negation and subtraction when scoring binary traces, and a regression test covers log loss and negative realized utility. The four primary effects and tests were unchanged. Metered pilots, prospective training, analysis, validation and reconstruction took 0.2088 CPU-core-hours. The nominal program balance is 13.0274 CPU-core-hours before earlier unmetered expenditure. The two prior Colab notebooks and the frozen confirmatory release were verified against their pins. This study used CPU because the observed limits concerned coverage, calibration and supplied structure. [Resource ledger](resource_ledger.json) · [Continuation manifest](continuation_manifest.json) · [Reconstruction](../../results/EAR-002/ea006e/reproduction_check.json) · [Figure provenance](../../results/EAR-002/ea006e/figures/provenance.json)

With the repository's locked Python dependencies installed, these commands regenerate the analytical outputs and analysis from the archived traces. The analytical commands write their output and resource metadata to the EA-006E result directory.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m experiments.ear002.audit_ea006e_p0
.venv/bin/python -m experiments.ear002.run_ea006e_analytical
.venv/bin/python -m experiments.ear002.analyze_ea006e --stage prospective
.venv/bin/python -m experiments.ear002.plot_ea006e
```

To reproduce prospective training, start from the freeze and use fresh output and work directories. The final analysis and plot commands use the current reporting revision. Each paired runner skips a pair only if both its trace and metadata already exist.

```bash
freeze=07c667870a96acb63315de87f0c57da474a19436
output=$(mktemp -d)
weights=$(mktemp -d)
checkout=$(mktemp -d)
git worktree add --detach "$checkout" "$freeze"
runner="$PWD/.venv/bin/python"
(
  cd "$checkout" || exit
  export PYTHONPATH="$PWD/src"
  for study in main measurement shifts; do
    "$runner" -m experiments.ear002.run_ea006e_online --stage prospective \
      --study "$study" --output "$output" --work-dir "$weights" || exit
  done
  "$runner" -m experiments.ear002.run_ea006e_composition --stage prospective \
    --output "$output" --work-dir "$weights"
)
"$runner" -m experiments.ear002.analyze_ea006e --stage prospective --root "$output"
"$runner" -m experiments.ear002.plot_ea006e --root "$output"
```

## J. Proposed subsequent studies

1. Measure the value of separate evaluation under a joint cap on label and simulator cost. Vary ordinary overlap and prespecify a held-out operational decision that can use the resulting forecast.
2. Compare shift detection, rolling calibration and joint measurement/world updating under unsignaled changes, with the same independently audited rows and a common-experience verified control.
3. Add a dependence-aware compositional model with the same atom information and evaluate it against the fixed product composer on matched common-shock and independent streams.
