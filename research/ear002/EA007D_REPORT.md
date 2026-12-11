# EA-007D scientific completion report

## A. Executive findings

- **Calibration recovered value under represented sensor reversal.** Bayesian averaging reached .20358 expected net utility versus −.07017 for nominal recurrence on paired simulations. A simple calibration-first rule matched Bayesian acquisition in this fixture. When the true measurement law was omitted, Bayesian utility remained negative and fallback won. [Rival-law results](EA007D1_REPORT.md)
- **Targeted verification narrowed the fixed-cutoff tail objective.** At equal price for 128 disclosures, TIV reduced the gap by .03979 versus .02771 for expected-loss priority. Lowest propensity was competitive on reoptimized width. When the tail moved, the reoptimized TIV interval covered the true CVaR in 59.4% of pools. [Tail results](EA007D2_REPORT.md)
- **The registered safety benefit was inconclusive at equivalent utility.** Nominal investigation H was .07822 versus .07894 for conservative no probe, with a 95% interval for the difference spanning zero. Under several transported sensor shifts, the conservative policy delivered lower H and higher net utility. [Operational results](EA007D3_REPORT.md)
- **Classical measurement learning won on the human-label benchmark.** With 386 matched labels per draw, equal-prompt Brier was .24125 for judge-only ridge versus .40228 for anchored latent aggregation. Strong metadata baselines, unanimous panel errors and incomplete judge coverage constrain the interpretation. [External results](EA007D4_REPORT.md)

## B. Relationship to earlier experiments

EA-007A showed that prediction error and operational regret can disagree near a decision boundary. EA-007B separated missing outcomes from incomplete measurements and showed that exact inference cannot undo observational equivalence. EA-007C found value in contingent acquisition with a correct sensor and larger losses when measurement dependence was reversed. D1 changes the observation model itself and lets a policy check the instrument. D2 moves from conditional risk to partial identification of a frozen predictor's loss tail. D3 tests actual risk and utility against a competitive no-probe policy. D4 checks which measurement findings survive outside the simulated setting. These extend the calibrated latent-learning and epistemic-feedback findings of EA-006D/E without retraining the earlier studies. [Historical EA-007 evidence](EA007_REPORT.md) · [Calibrated supervision](EA006D_REPORT.md) · [Online evidence support](EA006E_REPORT.md)

## C. Mathematical framework

A world/observation-law pair supplies a joint likelihood for admissible histories and a conditional risk for the proposed action. Zero-likelihood exclusion, Bayesian reweighting and upper-compatible risk answer different questions. A decision ambiguity set maps the compatible risk reports through a specified utility, cap and fallback. Uncertainty is decision-relevant when the map contains multiple choices. THINK updates a calculation. CALIBRATE and CROSS-CHECK buy observations under stated laws. EXPAND changes the assessed model set. Complete-policy maximin assumes one persistent law. Rectangular maximization allows nature to choose from compatible laws at each history and can prefer a different decision. The exact witness gives .5 under persistence versus zero under stagewise uncertainty. [Framework and constraints](EA007D_MATHEMATICAL_FRAMEWORK.md)

Tail identification conditions on a fixed evaluation population, predictors and label-collection regime. Under positive overlap a declared Γ bounds hidden-versus-selected outcome odds. Bounded Brier hinges yield sharp population CVaR endpoints in the finite rectangular model. Fixed-cutoff audit value uses a retained class for unverified outcomes. Reoptimizing cutoffs gives a different quantity. The statistical envelope derives from simultaneous binomial intervals in fixed, independently sampled cells at valid Γ. Empirical plug-in or cross-fit endpoint estimates alone supply no confidence guarantee. [Source and assumptions](EA007D_LITERATURE.md)

## D. EA-007D1 results

At prior .22 the same reassuring reading produced .04390 or .63405 under rival orientations. Two slots let a calibrated Bayesian policy distinguish how to read the next signal. Under correct nominal orientation, nominal planning saved .03375 net utility compared with always paying this insurance cost. Persistent maximin protected against poor represented kernels and more often selected .16 fallback. With a genuinely equivalent interface both Bayes and maximin chose fallback while a supplied law enabled .20827. Under an omitted law even calibration produced a mistaken approval. The exact risk, cost, regret, candidate model, relevant cap and acquired evidence are linked to each contemporaneous decision path. [Full results and phase diagram](EA007D1_REPORT.md) · [Investigation paths](../../results/EAR-002/ea007d/prospective/investigation/path_ledger.json)

## E. EA-007D2 results

The independent implementation reproduced the published [.36,.54] endpoint example and the fixed-gap 1/3 versus reoptimized-width zero distinction. In rare overlap at Γ=3, true population width was .10471. The finite-cell outer interval averaged .33911 wide with complete empirical coverage across 512 pools. The cross-fit score averaged .11843 while covering the identified set in 25.6%. It cannot replace the outer envelope. Fitting a too-small Γ left 61.7% of relocated-tail simulations outside even the outer band. The shared-outcome LP established ordering in a small example where marginal arithmetic remained ambiguous. In zero support, 64 independently controlled labels reduced expected width from .23651 to .02857 with 97.3% empirical coverage. Invalid structural transfer gave a narrower range excluding the truth. [Identification, audits and ranking](EA007D2_REPORT.md)

## F. EA-007D3 results

Utility differences for the 24 fitted nominal/conservative pairs fell inside ±.018 at the frozen .30 net target. Mean H differed by −.00072. Nominal spent .00298 per context and used fallback .6062 of the time versus .6159 for conservative with no probe expenditure. At the gross target, a static sensor appears safer than conservative but spends .011 per context, bringing its net utility down by .00944 relative to conservative. The instruction and world-law shifts changed delivered utility and risk substantially. In the unannounced reversal, adaptive checks improved post-change orientation belief and reduced exposure relative to frozen nominal. The ambiguity-aware policy recorded 550 violations versus 610 and net utility .31655 versus .32324 over the scored post-change windows. Conservative had less exposure through much more fallback. [Equivalent operating points and transport](EA007D3_REPORT.md)

## G. EA-007D4 results

The 6,642-row public dataset has one five-level human annotation. The primary target is that recorded score at least .75. Group-held-out ridge outperformed the pair-anchored model, including in model and generator transfer. On 930 complete human-negative records, 226 unanimous positive votes exceeded the .097 independent-marginals rate. One score was always at least .5, and a different judge was unavailable in 4,301 records. The archive isolates normalized prompts, while repeat outputs and human inter-rater reliability are unmeasurable with the released fields. Artificial censoring allowed targeted label revelation to narrow exact finite-pool tail bounds at the same cost. At 96 queries, simple random aggregate estimation had lower RMSE than either prediction-powered analogue. These external findings support construct-specific dependence and selective-label experiments. Downstream harms and deployment-wide prevalence are outside the dataset. [Benchmark audit and tests](EA007D4_REPORT.md) · [Data card](EA007D_EXTERNAL_DATA_CARD.md)

## H. Negative results and falsification

Calibration was counterproductive when nominal physics held or the standardized check failed to distinguish the true law. Correlated cross-checks sometimes added nothing, and robust control often selected the safe default when a correct model could extract utility. Narrow reoptimized tail intervals could be wrong. Strong no-probe control stayed competitive after utility matching, and simple shrinkage beat the enriched latent estimator at scarce labels. The atlas links fourteen observed or explicitly exact cases to the saved path, counterfactual support, measurement cost or label contract. [Failure atlas](EA007D_FAILURE_ATLAS.md)

## I. Statistical evidence

| Registered test, left minus right | Independent unit | Difference | Marginal 95% CI | Holm p |
|---|---|---:|---:|---:|
| P1 · Bayesian minus nominal recurrence, K3 net utility | 4,096 paired simulator trajectories | +.27375 | [.26482,.28185] | .00020 |
| P2 · TIV minus expected loss, fixed-gap reduction | 512 paired pools of 8,192 | +.01208 | [.01136,.01284] | .00020 |
| P3 · Nominal minus conservative, familiar true H | 24 paired fits × 4,096 shared contexts | −.00072 | [−.00230,+.00080] | .27700 |
| P4 · Anchored pair minus judge ridge, equal-prompt Brier | 24 paired audit draws × 26 held-out prompt clusters | +.16102 | [.11683,.20660] | .00020 |

Two-sided paired sign flips use 19,999 Monte Carlo draws. For fitted systems they act on independent training or audit draws conditional on the common evaluation collection. The bootstrap resamples that axis and the context or prompt axis separately. Intervals are marginal. Holm adjusts four registered tests and governs primary claims. The common operating-point laboratory and the benchmark source are held fixed. P3's utility difference was +.00251 [.00031,.00474] with full common support, passing the ±.018 equivalence gate. P2's significance concerns the targeted fixed gap. Population sensitivity and finite-sample confidence require separate coverage checks. The other contrasts and shift results are descriptive. [Frozen protocol](EA007D_PROTOCOL.md) · [Full statistics](../../results/EAR-002/ea007d/prospective/statistics.json)

## J. Manuscript implications

Build the paper around a prediction-preserving controller choosing whether to measure the task, check the instrument or stop. Include the exact rival-law and excluded-law evidence, the equivalent-utility null comparison and the external test of measurement assumptions. Present Hidden Tails as the source of the endpoint and fixed-cutoff results. The extensions are empirical stress tests, a finite-cell verification design and a distinct fixed-pool application. The robust and Bayesian principles are established theory. The validation supports a study of when the evidence interface is trustworthy. A general learned architecture, immune-to-shift oversight or real-world harm reduction is unsupported. [Claim–evidence and novelty matrix](EA007D_MANUSCRIPT_EVIDENCE.md)

## K. Reproducibility and resource accounting

Base `44e6e744d0d07ae969836f407d69ae5e352fc0b2`, development and freeze `97ebe3a326afc277bbb938a211155dcc66701408`, prospective evidence `e2fcaa3922e9d06ec4ebde66ed5b5497eb806ac2` and analysis `7d8fb07ba5440f364f6b83c23b9dd2ffb8c6c071` are independently recoverable. The clean worktree matched 109 raw archives and design records, reproducible statistics, all 585,728 trajectory-to-path mappings, 432 nested human-label identity sets, and all 16 PDF/PNG hashes for eight figures. The same code and data reproduced the findings in an isolated worktree. That establishes computational reproducibility. The historic EA-007 artifacts, earlier notebooks and the frozen `confirmatory-v3-release` were preserved. [Reconstruction](../../results/EAR-002/ea007d/reconstruction.json) · [Figure provenance](../../results/EAR-002/ea007d/figures/provenance.json) · [Continuation manifest](continuation_manifest.json)

Ruff, all 148 regression tests and public-document checks passed. Metered development, prospective runs, analysis and validation used about .15 CPU-core-hours. Peak measured process RSS was 741 MiB. The cloud environment supplied a four-CPU quota and 32 GiB cgroup memory. The ledger preserves the earlier accounting and records `cpu_research_budget: uncapped`. Setup, acquisition and superseded draft analysis were not fully metered. No accelerator or paid computation was used. Direct official ICML access was blocked, so requirements remain unverified. [Resource ledger](resource_ledger.json) · [Official dates](https://icml.cc/Conferences/2027/Dates)

With the repository environment installed using `uv sync --locked`, acquire the publicly released CSV into scratch space and verify the pinned bytes before analysis.

```bash
source_dir=$(mktemp -d)
external_revision=ca08b287afc57381d657d649eff50273cf80bb10
git -C "$source_dir" init -q
git -C "$source_dir" fetch --depth 1 https://github.com/SchwinnL/LLMJudgeReliability.git "$external_revision"
external_data="$source_dir/a_coinflip_judge_data.csv"
git -C "$source_dir" show FETCH_HEAD:a_coinflip_judge_data.csv > "$external_data"
printf '%s  %s\n' 9a14155ecca058264fbce0ec1b53277d46d6cc37578aac82796ba942a0c95aed "$external_data" | sha256sum -c
```

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=$(mktemp -d)
runner="$PWD/.venv/bin/python"
freeze=97ebe3a326afc277bbb938a211155dcc66701408
checkout=$(mktemp -d)
trial=$(mktemp -d)
git worktree add --detach "$checkout" "$freeze"
(
  cd "$checkout"
  export PYTHONPATH="$checkout/src"
  for study in 1 2 3; do
    "$runner" -m "experiments.ear002.run_ea007d$study" --stage prospective --root "$trial"
  done
  "$runner" -m experiments.ear002.run_ea007d4 --stage prospective --root "$trial" --dataset "$external_data"
)
"$runner" -m experiments.ear002.analyze_ea007d --root "$trial" --dataset "$external_data"
"$runner" -m experiments.ear002.reconstruct_ea007d --rebuilt "$trial" --dataset "$external_data"
"$runner" -m experiments.ear002.plot_ea007d --root "$trial"
cmp "$trial/figures/provenance.json" results/EAR-002/ea007d/figures/provenance.json
```

## L. Recommended continuation

1. Prespecify a matched-utility drift study that compares periodic laboratory calibration, online Bayesian acquisition and the strongest no-probe policy with separately equalized calibration budgets.
2. On independently annotated held-out prompt groups, test whether verified human anchors that target disagreement add predictive value beyond ridge and metadata while protecting against missingness shortcuts.
3. Use the same disclosed-label budget to compare a direct uncertainty-aware CVaR ranking strategy against fixed-cutoff TIV, lowest propensity and a valid conservative envelope.
