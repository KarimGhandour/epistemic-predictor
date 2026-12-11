# EA-007E · Model criticism and the limits of investigation

## A. Executive findings

Bayesian investigation reduced expected violations by **0.302 percentage points** at matched familiar utility. Under an excluded sensor law it produced more violations and less utility than conservative control. An alarm can reveal inconsistency yet give no useful advice on how to respond. On a second external dataset, the latent model was overconfident despite ranking items about as well as ridge. The most defensible contribution is an empirical characterization of failure.

## B. External dataset reconciliation

[The manuscript and release disagree](EA007E_DATASET_RECONCILIATION.md). Under the ascending interpretation, level 3 or higher maps to 5205 of 6642, and 1437 fall below it. Keep the historical threshold of .75 for the original 4171 positives. Judge-selected records support conditional comparisons only.

## C. External measurement failure decomposition

[Historical replay](EA007E1_REPORT.md) matched the nine substantive forecasts on all 24 draws. Increasing the fit length did not repair deteriorating predictive performance. Jointly modeling one pair of dependent judges barely changed Brier loss. Switching the score threshold to .50 retained a large disadvantage (.326 versus .189).

## D. Modular and protected learning results

With independent synthetic channels, full coupling scored .071 against ridge .121. With copied channels the ordering reversed (.277 versus .191). Cutting feedback protected prevalence but left the likelihood for new readings exposed. On VerifyBench-Hard, full, partial and cut losses differed by less than .001 at 36 labels. Disabling the extra metadata available to ridge did not reverse the external ordering. A small blend was competitive. There is no established general-purpose gate.

## E. Model-family criticism and detectability

[Eleven conditions](EA007E2_REPORT.md) distinguish a supported reversal, excluded laws, selected evidence, nuisance alarms, correlated failures and indistinguishable worlds. On correlated errors, adding an agreement test to classical diagnostics removed an apparent advantage. Rechecking a duplicate channel cut payoff by .022 without correcting any errors.

## F. ARED and closest-method implementation audit

[Primary-source limits](EA007E_LITERATURE.md) prevent a faithful ARED claim. Our analogue solves a finite joint design/action minimax objective. It gives both rivals the same observations, prices, choices, replanning rights and STOP. The [mathematical checks](EA007E_MATHEMATICAL_FRAMEWORK.md) explain how persistence, decision sufficiency and observational equivalence affect interpretation.

## G. Independent benchmark results

[Benchmark cards](EA007E_BENCHMARK_CARDS.md) document acquisition and licensing. The external math dataset contains 250 items across 52,500 ratings. Only 100 items form the held-out test. On externally specified CUBE-NM, reading the routed block raised nearest-code accuracy from .283 to .874 compared with always reading the first block. The inversion, objectives and costs are our synthetic extensions.

## H. Component ablations and decision-specification transfer

[Transfer experiments](EA007E3_REPORT.md) show lower average regret for an optimizer given the actual orientation mixture than for worst-case planning. On the adverse orientation the ordering reversed. At high cost, both adaptive optimizers stopped. In 24 supplementary fits, action-payoff tables preserved the full class information. Both approaches chose identical trajectories after reward relabeling.

## I. Fresh operational confirmation

All 32 training pairs supported .30 net calibration on the same independent 2400-case laboratory panel. The utility gap was −.000083 [−.001976, .001649], within ±.018. Bayesian investigation bought a reading on 17.59% of cases, used fallback on 59.95% versus 60.57%, and reduced secondary expected harm from .03291 to .03224. These are single nominated decisions in a synthetic environment. The earlier nominal D3 result stays inconclusive.

## J. Negative results and impossibility cases

The [failure atlas](EA007E_FAILURE_ATLAS.md) identifies concrete trajectories. Under K4 even an unlimited number of permitted checks cannot distinguish the two observation laws. A model can become more confident in an incorrect decision. The same test may correctly detect a nuisance shift and still cause unnecessary fallback. An excluded sensor shift raised Bayesian H to .0825 versus .0805 while reducing net to .2905 versus .2992.

## K. Registered statistical evidence

[Freeze](EA007E_PROTOCOL.md) · [Paired results](../../results/EAR-002/ea007e/prospective/statistics.json). Differences are first minus second. Intervals are marginal 95% bootstrap intervals. Sign flips condition on realized evaluation panels. Holm covers all four. The decision rule additionally requires interval support in the predicted direction and applicable gates.

|Contrast|First|Second|Difference [interval]|Holm p|Decision|
|---|---:|---:|---|---:|---|
|P1 Brier, anchored vs ridge|.11313|.09812|+.01502 [−.00737, .04350]|.0002|Unsupported, crossed interval spans zero|
|P2 timely detection, targeted vs classical joint|.55383|.55420|−.00037 [−.00146, .00073]|.6582|Unsupported, both pass false-alarm gate|
|P3 average regret, Bayes vs flexible minimax|.19223|.21508|−.02285 [−.03838, −.00791]|.0048|Supported for the evaluated mixture|
|P4 expected H, Bayes vs conservative|.07746|.08048|−.00302 [−.00435, −.00175]|.0002|Supported on familiar panel|

No missing fits. P1 crosses 32 label orders with 100 items, P4 crosses 32 fits with 4096 contexts. The shared calibration set is fixed. P2 uses 8192 independent streams and P3 uses 4096 independent contexts, each averaged across five changes. P1's small conditional p-value reflects consistency over orders for this particular panel. Resampling items adds substantial uncertainty. All secondary comparisons and the access audit are exploratory.

## L. Manuscript contribution assessment

[Recommend a focused failure study](EA007E_MANUSCRIPT_EVIDENCE.md). The data support claims about confidence, conditional measurement dependence and the costs of intervention. There is no evidence of a new general planning formalism or of superiority over published ARED.

## M. Reproducibility and resource accounting

Start 0b9473d, development a3d2048, freeze 7fd0d7d, raw 4d509d6, analysis c0168de, secondary controls 9922c31. A clean worktree at the freeze regenerated 2006 prospective arrays. The scoring code reproduced the complete statistical summary on those arrays. The historical replay and seven rendered figures matched byte for byte. The [checker](../../results/EAR-002/ea007e/reconstruction.json) verifies 82 files, checks 344064 query paths and recomputes alarms from the archived bits. The readback converts unpacked bytes to Boolean before summing to avoid unsigned subtraction. Training and evaluation outputs were unchanged. The secondary runs also reproduced unchanged in a detached checkout at 9922c31. This is computational reconstruction, with no independent scientific replication.

The [ledger](resource_ledger.json) records about .150 CPU-core-hours for metered work and peak single-process RSS 956 MiB. Initial exploratory, secondary reconstruction and publication overhead are incompletely metered. No accelerator, paid service or locked evaluation was used. Ruff and 160 tests passed, including public Markdown checks.

Run in an installed checkout with a fresh scratch directory. The development records predate the freeze, so use another destination for pilots. The following Bash commands leave the research archives intact apart from regenerating the checker manifest.

```bash
uv sync --locked
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=$(mktemp -d)
export MPLCONFIGDIR="$tmp/mpl"
git clone -q https://github.com/google-research/ljer "$tmp/lj"
git -C "$tmp/lj" checkout -q e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca
git clone -q https://github.com/SchwinnL/LLMJudgeReliability "$tmp/j"
git -C "$tmp/j" checkout -q ca08b287afc57381d657d649eff50273cf80bb10
ratings="$tmp/lj/data/ratings.csv"
out="$tmp/results"
mkdir -p "$out/history"
py="$PWD/.venv/bin/python"
git worktree add --detach "$tmp/freeze" 7fd0d7d
(
  cd "$tmp/freeze"
  export PYTHONPATH="$PWD/src"
  for s in measurement criticism cube transfer; do
    "$py" -m experiments.ear002.run_ea007e prospective "$s" --ratings "$ratings" --root "$out"
  done
)
"$py" -m experiments.ear002.ea007e_history "$tmp/j/a_coinflip_judge_data.csv" "$out/history/replay.json"
"$py" -m experiments.ear002.analyze_ea007e "$ratings" "$out"
"$py" -m experiments.ear002.plot_ea007e "$out"
"$py" -m experiments.ear002.reconstruct_ea007e "$out"
.venv/bin/ruff check src tests experiments
"$py" -m pytest
```

To regenerate the exploratory controls in a separate checkout at 9922c31, run modules experiments.ear002.ea007e_controls, ea007e_access and ea007e_acquisition under the same package with the ratings path, then experiments.ear002.ea007e_factorial. They write to that checkout's results directory. [Figure provenance](../../results/EAR-002/ea007e/figures/manifest.json).

## N. Recommended continuation

1. Validate overconfidence and conditional dependence on a larger, independently adjudicated panel with documented sampling.
2. Compare the finite planner against a verified implementation of the closest robust design objective with equal adaptation rights.
3. Test whether affordable independent standards can resolve specific excluded laws while preserving matched utility.

These are proposals only.
