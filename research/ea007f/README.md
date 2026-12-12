# ICML27-LH001 · Validation record

[Lock](protocol.md) · [Numerical archive](../../results/EA007F) · [Previous synthesis](../ear002/EA007E_REPORT.md)

## Evidence inventory

* A–C give finite decision and identification examples. D1 distinguishes represented from excluded laws. D2's selective-label bounds concern a different estimand and are outside this analysis.
* D4 registered prompt transfer on selected annotations. Archived EM and judge ridge Brier were .40228 and .24125 under the stricter score definition. E's historical replay is retrospective. Its first fit's likelihood improved from −19421 to −18787 while Brier rose from .3051 to .3740. S0/S1 simulation at 16 anchors changed full versus ridge from .071/.121 to .277/.191.
* E1 external Brier was inconclusive when resampling items. E2 targeted alarms tied a strong classical test. E3's 32-fit familiar synthetic comparison reduced violations by .302 percentage points at matched utility. The transported excluded mechanism reversed the ordering. The independent CUBE generator and its modified sign experiment do not reproduce published ARED. No such claim enters this analysis.
* F1 is newly locked analysis of previously exposed observations. F2–F3 are exact finite population calculations with scalar numerical fitting. Re-running the same software in a clean checkout is a reconstruction. The separate sequential likelihood calculation checks arithmetic, not scientific independence.

## Data qualification

Use the two [pinned repositories and licensing notes](../ear002/EA007E_BENCHMARK_CARDS.md) and the [ordinal reconciliation](../ear002/EA007E_DATASET_RECONCILIATION.md). JudgeStressTest.csv SHA-256 is a09b17d1aae29231bd41f4e7c8b9d083698443cc0c0cb4398409ced73c39c13b. Of 971 rows, 532 have IDs and the other 439 have distinct available generations. All 96 normalized prompt groups, five generation methods and four models overlap the parent pool. Matching by prompt, model, method and five non-GPT scores uniquely links every row. Matched human values agree. No output equivalence claim is possible for missing text. The paper describes balancing and selection on judge mistakes, with a leave-one-judge-out analysis. We use released membership, without reconstructing each author's per-judge subset. GPT-5 missingness is 441/971 versus 4301/6642. Pool counts are 5205 at .50 and 4171 at .75 with 1034 midpoint. Seven gate scores equal .50 and all others exceed it. No population extrapolation.

Research Radar at a2dc9ce886e05587addfaf52b08af927b3ccb60d had reported aggregate stress prevalence and accuracies before the lock. Its association of LJER with 2510.23874 remains secondary here. Inspected five Stan specifications in the LJER checkout. m1 and m2 are binomial with box versus sum constraints, m3 beta-binomial, m4 heterogeneous and m5 semi-supervised. Our count likelihoods are class-conditional plug-in adaptations. They use 36 disclosed VB outcomes per order, never hard outcomes for fitting. The 52,500 verdict attempts contain 3058 missing values across 250 items. Only 100 hard items enter each test. No new labels purchased.

## Results and caveats

The equal-prompt EM minus ridge Brier gap on stress was +.20418 [.16581,.24426]. Rows outside stress scored .1637 versus .0773, stress .9043 versus .6893. Stress AUROC was .0054 versus .0281, an error-selected reversal. Temperature scaling gave .6444, stacking .7074 and a constant half .25. Normalized ranked probability losses for four thresholds were .129 outside and .442 inside stress. The analogous three-class scores were .128 and .584. Ridge logistic transfer on LJER gave .0984 verbatim and .4054 without a reference. In stable.csv concentration zero denotes binomial. Rounded raw probabilities sometimes saturate and yield infinite log losses. The independent sequential updates recover stable log losses and match every count forecast to numerical tolerance.

At prevalence .3, accuracy .8 and multiplicity five, counting copies at inference alone costs .11685 excess Brier versus .00120 for fitting alone. The ordering holds in 26/27 duplicate cells, with exception .1/.65/2. At the central .25 decline cost no check was bought and expected loss remained .1166. At .15 a fresh check improved loss from .08244 to .075384 while duplication raised it to .092184. Among 27 initially correct settings only ten bought evidence. No algorithmic or deployment guarantee follows.

## Reproduction

Use uv sync --locked and the repository Python. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Clone SchwinnL/LLMJudgeReliability at ca08b287afc57381d657d649eff50273cf80bb10 and google-research/ljer at e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca outside Git working files. Set J and L to their directories. Use an isolated checkout for regeneration.

```bash
mkdir -p results/EA007F
set -- "$J/a_coinflip_judge_data.csv" "$J/JudgeStressTest.csv" "$L/data/ratings.csv"
python -m experiments.ear002.ea007f run "$@"
python -m experiments.ear002.analyze_ea007f "$@"
python -m experiments.ear002.verify_ea007f "$3"
python -m pytest
```

Freeze ab36b52, evidence 2ff7f19, statistics 0159c2e. Run generation at the freeze and remaining modules at final head. The clean worktree reproduced both NPZ files and exact.csv byte for byte. Records store order, fold, threshold, temperature, blend weight, eight stacking weights and 386 training row indices. Read external arrays as order, target, row, method in analyzer order. Group bootstrap uses independent uniform multinomial proportions on both axes and percentile endpoints. The full manuscript is withheld for private review. Review requests are in the [outbox](../icml27_exchange/astra/INDEX.jsonl).
