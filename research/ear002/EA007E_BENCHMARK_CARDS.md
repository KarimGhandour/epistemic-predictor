# Benchmark cards and acquisition

Use ordinary Git checkouts outside the repository. Read only the listed data and documentation. No model calls are required.

| Source and revision | Provenance and use |
|---|---|
| [Schwinn et al.](https://github.com/SchwinnL/LLMJudgeReliability/tree/ca08b287afc57381d657d649eff50273cf80bb10) | MIT. Full a_coinflip_judge_data.csv SHA-256 9a14155ecca058264fbce0ec1b53277d46d6cc37578aac82796ba942a0c95aed and paper PDF 40d93a6c693b1538dce2260927701ced333ef09befcc531b909efdf0b9e6b281. [Selection audit](EA007E_DATASET_RECONCILIATION.md). |
| [Google Research LJER](https://github.com/google-research/ljer/tree/e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca) | data/ratings.csv SHA-256 08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd. Code Apache 2.0. The datasheet lists “CC0 / CC BY 4.0” for ratings without settling the choice. Credit the LJER authors and VerifyBench creators. Only derived research results here. |
| [AFABench, Schütz et al.](https://github.com/Linusaronsson/AFA-Benchmark/tree/8ebf5e9f0287a7dac09218e1c3c9684b546faddb) | MIT. Repository identifies 2508.14734. Independently implemented the CUBE-NM generation rule from CubeNMDataset and configuration. No external weights. |
| [TestBED](https://github.com/testbed-benchmark/testbed/tree/7cd7072f3bca0ca6b6292d0d1c1e646b816b8a4c) | Apache 2.0. Kerrigan et al. identify 2611.06633. Reviewed task and designer interfaces including LocationFinding and ActionBED tests. No verified ARED recipe. Kept the benchmark pair to CUBE and LJER, with no third application or medical inference. |

### LJER

The README identifies *Estimating LLM Judge Error Rates and Outcome Prevalence with Limited or No Gold Labels* but has a placeholder citation. Association with 2510.23874 remains unverified. The task predicts whether a mathematical completion is correct according to benchmark gold. The collection code joins source IDs and reference outcomes. Those labels predate judge queries. Independent re-adjudication would require source text and resolution of disputed cases. No operational outcomes are available.

150 VerifyBench items were stratified on gold and answer type, with at most one completion per question. 100 VerifyBench-Hard items were sampled separately, 24 positive. ID disjointness is verifiable. Underlying textual overlap across sources cannot be excluded. The authors note possible overlap between generator and judge models. The 52,500 rows cross 250 items with seven judges, three prompt conditions and ten rounds. Exactly 3058 verdicts are missing. Grouping by item prevents round leakage. The verbatim panel has 10295/10500 and 6726/7000 usable judgments. Failures cluster within judge and item. Average observed verdicts within each judge, treating all-missing cells explicitly. Preserve the item-level denominator. Binary EM uses ≥.5. Ridge imputes .5 with a missing indicator. The registered mean character count is judge-output metadata over all arms, including non-verbatim rounds. A supplementary no-length control removes this asymmetry.

### CUBE-NM

With seed 123 and 1000 examples, observe noisy one-hot context (five choices, Gaussian SD .1). In its ten-dimensional block, class j determines the three coordinates starting at j carrying its least-significant-first bits. Independent Gaussian noise has SD .3 and nuisance means are .5. Route by maximum observed context. Nearest-code accuracy .874 versus .283 reading only block zero. These are setting checks, not a reproduction of an author leaderboard score.

The extension grants free context, thresholds measurements at .5, and reverses **all** signs with probability .30 per case. A purchasable standard has accuracy .90 on polarity. A case gets three distinct acquisitions at most. Routing happened to be correct on all 4096 prospective cases. The planner assumes correct routing. Utility concerns classification only. The original benchmark contains no safety outcomes.
