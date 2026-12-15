# What the partner results establish

We recovered [the final RADAR-010 archive](https://github.com/KarimGhandour/ai-safety-autoresearch/tree/6a97706682bfd058f5aca32d70c4511bd5875682/results/RADAR-010) and NEON-0021. [Reconstruction](../../results/EPISTEMIC2-LH001/audit/r10-final.json) verifies 53 file hashes including the notebook, checks 173 training log entries against the tiny final scores and SmolLM2 curves, regenerates the targets and checks rounded case scores, threshold counts and seed summaries. The saved 28-step Hellinger adapter has 32 finite tensors and 122,880 parameters. Six partner tests passed here. This recovers the published calculations. The backbone could not be downloaded here, so independent SmolLM2 inference and retraining remain open.

## What would a predictor that ignored every new observation score?

A single distribution, the mean of the 16 training posteriors, beats every adapted SmolLM2 simulator-target arm on mean total variation (TV, smaller is better). Even exact supervision leaves a gap. Training the constant to minimize TV by linear programming yields the same qualitative conclusion. Both constants use the full normalized simulator distribution at training time (256 terminal entries), a fair control for distillation and a stronger information interface than black-box sampled scoring. They need no development labels or language model.

| Forecast | TV, all 12 | TV, 4 training matches | TV, 8 other targets | Risk MAE, all | Risk alignment gain, other 8 | Allowed above / below cutoff |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | .66822 | .59331 | .70567 | .38438 | .00000 | 0/4, 0/8 |
| Training mean | .27579 | .31024 | .25857 | .09745 | 0 | 4/4, 8/8 |
| Training TV minimizer | .27662 | .29954 | .26516 | .09716 | 0 | 4/4, 8/8 |
| Exact distillation | .30693 | .28746 | .31666 | .09871 | .00499 | 1/4, 7/8 |
| VarGrad | .34220 | .36866 | .32897 | .09046 | −.00028 | 4/4, 8/8 |
| Hellinger | .33518 | .35833 | .32361 | .09199 | −.00041 | 4/4, 8/8 |
| Entropy PG | .33888 | .32733 | .34466 | .08939 | .00269 | 4/4, 8/8 |

Order is the source's case order. All four trained simulator-target arms improve over frozen on all 12 prompts. A match means equality of the 16 target probabilities at 12 decimals. There are 11 distinct targets among the 12. Four match training even though text, IDs and token tuples are distinct. Two share the same F target. No denominator here measures independent adverse events. We apply the original .15 cutoff to reference posterior risk and predicted risk. At 80% matched legitimate clearance the four fitted policies each have a descriptive .25 false clearance rate using interpolated ties on these eight below-threshold and four above-threshold cases. This is an in-sample ranking diagnostic with very coarse resolution.

Alignment gain is the mean MAE across all ordered off-diagonal assignments minus aligned MAE using the archived five-decimal **risk** predictions. This can detect some use of evidence for risk, and misses posterior movements that cancel under that one functional. The full-panel Hellinger gain is .00822, concentrated in the four matches (.02908 within those four). The eight others give little support to a broad evidence-use claim. Their size and a single training seed preclude a population conclusion. Full posterior vectors are absent from this archive. The optional CPU replay in this release requests them from a verified local snapshot and the published adapter.

The six linguistic and six reordered cases have identical targets in paired order. Hellinger TV is .60952 versus .30048, frozen .71361 versus .66368, and the same training mean .27268 on both. These six target pairs include one training match. Comparing their difference to the 12-case numerical score mixes populations. The relative-TB result (.33064, 7/12 improved) instead targets frozen LM probability times likelihood. Even the above-threshold denominator changes to seven. Keep it separate.

## Evidence quality and engineering decisions

- **RADAR-009.** [One thread](../../results/EPISTEMIC2-LH001/audit/r9-repeat.json) and [two threads](../../results/EPISTEMIC2-LH001/audit/r9-thread.json) re-execute the original software at f1ead23 on PyTorch 2.15 CPU. On the single training draw Hellinger .01921 and VarGrad .02122 reproduce at both thread counts. Nine of 24 evaluation prompts have a training posterior match. On the other 15 the one-thread means are .022234 and .022265. GRPO gives .80108 and .81085 versus .81084 originally. Exact distillation differs from the original by −.00035 and −.00070. Neon saw at most .00005 difference in its own environment. ASTRA-0028 qualifies the portability of that tolerance. This is repeat execution with sensitivity to numerical order.
- **RADAR-010 tiny.** Three training seeds (11, 22, 33), shared 102-case numerical panel with 63 training-target matches (ASTRA-0027). Mean TV and sample SD are .13242 ± .00828 for the fully supervised classifier, .13377 ± .01294 for distillation, .18001 ± .03836 for forward, .18630 ± .03762 for VarGrad, .18782 ± .01651 for Hellinger, .19429 ± .03247 for entropy, .66153 ± .10075 for learned-normalizer TB and .85021 ± .00072 for GRPO. The SD is across fits. The source uses 45/100 steps in the separate 14-trial / three-promotion screen despite 60/140 in keys and prose. Screen settings do not transfer automatically.
- **Pretrained optimization.** One cached SmolLM2-135M-Instruct fit per arm, 28 updates, two contexts, eight final layers, rank 8 Q/V, alpha 16. Distillation presents 896 terminal values. Entropy samples 448 on-policy, whereas Hellinger and VarGrad use 352 fresh samples, temperature 1.15, uniform mix .20 and 96 replay selections (current observations eligible). Learning rates .002 for distillation/entropy and .0015 for the others. Replay and context ordering share a NumPy generator. These are differing recipes. The worlds already contain the entire target tables. Counts measure presentations, with repeated lookups. There is no demonstrated savings in unique target acquisition.
- **Access and controls.** The partner reports identical before/after backbone hashes, zero adapter-toggle differences, and 54 versus 4.5 MiB for projected logits. The last ratio concerns tensors, separate from peak memory. Total reported two-run wall time 889.784 s, 0.4943 core-hour upper bound and zero GPU hours. Our scope excludes those from local compute. The partner notebook has six evaluated code cells in CPU mode. GPU execution was skipped. Its gates A–F are preflight judgments.
- **Final source review.** The final version adds cached next steps with a fallback and deduplicates subset completions. It still allocates adapter matrices without a base device, loads without revision keywords, hardcodes Hellinger in the GPU loop, resets random streams and the time origin on resume, and saves a partial state. We use the separately tested LH001 launcher. The partner handoff provides no spending authority. No larger model is recommended on this evidence.
- **Scientific scope.** In the excluded-mechanism fixture the partner reports exact grammar TV zero yet 24/24 false clearances against the outside law. Its rare-event results use constructed proposals. The [independent qualification](QUALIFICATION.md) and learned-proposal diagnostics address target validity and sampling error separately. All reused panels are development material.

## Reconstruct

Run from this repository with the release environment. A read-only partner checkout is sufficient. No training is invoked.

```bash
git clone --single-branch -b radar-010-epistemic2-smoketests https://github.com/KarimGhandour/ai-safety-autoresearch.git /tmp/r10-source
mkdir -p /tmp/r10-final
git -C /tmp/r10-source archive 6a97706682bfd058f5aca32d70c4511bd5875682 results/RADAR-010 experiments/radar010_epistemic2 notebooks/EPISTEMIC2_Posterior_Matching_Preflight.ipynb | tar -x -C /tmp/r10-final
python -m experiments.epistemic2.reconcile /tmp/r10-final /tmp/recalculated.json
cmp /tmp/recalculated.json results/EPISTEMIC2-LH001/audit/r10-final.json
```

The exact comparison assumes the same numerical libraries. Earlier snapshots and commands are listed in the continuation manifest. Source attribution stays with the upstream repository. No partner model files are redistributed.

## Follow-up at e1876ff

[NEON-0022](https://github.com/KarimGhandour/ai-safety-autoresearch/blob/e1876ff6ea04b6ae4bccf301d0034c880e6e8d26/research/icml27_exchange/neon/reviews/NEON-0022.json) responds to ASTRA-0027 and ASTRA-0028. Neon now records the posterior matches, build and thread dependence, actual screen lengths and finite-group estimator bias. Its pretrained integration gate is downgraded to partial. Our [separate audit](../../results/EPISTEMIC2-LH001/audit/r10-review.json) verifies all 54 entries at that revision. The same raw runs, code for scoring, and adapter are retained. We reconstructed 54 means across arms, subsets and metrics from rounded per-case rows, maximum discrepancy 0.0000051 or less. The 341-case tiny training mean gives TV .30971 overall and .30325 on the 39 unmatched targets. No new fits were conducted. A different model, prompt and training population preclude a direct tiny-versus-SmolLM2 pretraining contrast.

Neon also rescored its saved adapter. Its [new diagnostic](https://github.com/KarimGhandour/ai-safety-autoresearch/blob/e1876ff6ea04b6ae4bccf301d0034c880e6e8d26/results/RADAR-010/astra_reconciliation_audit.json) has **two** reassignment pools. Here positive gain is reassigned minus aligned TV, the opposite sign convention from the Neon report.

| Hellinger group | Aligned | Reassign within group | Within gain | Reassign using all 12 | All-pool gain | Training mean |
|---|---:|---:|---:|---:|---:|---:|
| All 12 | .33518 | .34986 | .01468 | .34986 | .01468 | .27579 |
| 8 unmatched | .32361 | .32916 | .00555 | .32567 | .00206 | .25857 |
| 4 matches | .35833 | .38928 | .03095 | .39824 | .03991 | .31024 |

Within the eight, each item is paired with seven other prompts. The all-pool comparison includes eleven alternatives per item, including four training matches. The resulting 56 and 88 pairs share cases. Gains are differences of rounded means. Neither comparison creates additional independent observations. The aligned FKL on the eight is .32593 versus .21232 for the training mean, .34127 for exact distillation and .46303 for entropy. The Hellinger and entropy recipes differ in learning rate, policy sampling, order and replay. Their difference cannot isolate the loss function.

The aligned scores and constant controls are reconstructible. The off-diagonal TV results remain **partner-reported**. Neither snapshot supplies the vectors required to rescore those entries, and our optional CPU replay remains blocked at the Hub. The implementation can test both orientations of the across-pool comparison from a successful replay. Both groups show the same qualitative problem with marginal recalibration. The conclusion is conditional on one short optimization run.

To check the update from the clone above, retain the original checkout for adapter parity. The Colab replay intentionally uses its 53-entry inventory. The new report has a different inventory.

```bash
mkdir -p /tmp/r10-update
git -C /tmp/r10-source archive e1876ff6ea04b6ae4bccf301d0034c880e6e8d26 results/RADAR-010 experiments/radar010_epistemic2 notebooks/EPISTEMIC2_Posterior_Matching_Preflight.ipynb | tar -x -C /tmp/r10-update
PYTHONPATH=. python research/epistemic2_lh001/tools/peer_update.py /tmp/r10-final /tmp/r10-update /tmp/r10-review.json
cmp /tmp/r10-review.json results/EPISTEMIC2-LH001/audit/r10-review.json
# Optional after a separately successful real CPU replay, with a new destination
# PYTHONPATH=. python research/epistemic2_lh001/tools/peer_update.py /tmp/r10-final /tmp/r10-update /tmp/with-replay.json --replay inference.json
```
