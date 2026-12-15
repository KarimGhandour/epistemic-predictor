# LH001 claim and evidence matrix

Paths below are relative to [the archive](../../results/EPISTEMIC2-LH001). D denotes `development/`, S denotes `consolidated/sensitivity.json`. [Protocol](DEVELOPMENT.md) and [math](QUALIFICATION.md) specify the objectives. All learned results are developmental. No held-back evaluation or multiplicity-adjusted claim. No additional independence is attributed to repeated cases.

| ID | Claim under test and result | Evidence and unit | What could change the conclusion |
|---|---|---|---|
| M1 | On matched fresh draws VarGrad equals scaled RLOO. Group-normalized Hellinger has finite-sample bias. | `audit/qualification.json`, exact finite group, `tests/epistemic2/test_math.py` | Different behavior policy, clipping, replay or target. Gradient direction alone does not imply equal fits. |
| M2 | Constrained sequence probabilities can be scored and sampled consistently. | `tests/epistemic2/test_decoder.py`, `integration/cpu-v1`, captured CPU fixtures | Live Qwen tokenization and precision require independent checks. |
| P1 | A small transformer learned posterior outputs. In the RADAR-009 repeat Hellinger and VarGrad reached .01921 and .02122 TV. | `audit/r9-repeat.json`, `audit/r9-thread.json`, same software and prompts | Nine of 24 posterior matches. Thread-sensitive GRPO. |
| P2 | SmolLM2 improved on frozen but lost to the mean on eight distinct-from-training targets. | `audit/r10-final.json`, `audit/r10-review.json`, one training run per recipe, repeated items | Aligned metrics reconstructed from logs. Both reassignment values attributed to NEON-0022. Missing vectors preclude rescore. |
| A1 | On the 24 ordinary cases, pretrained readout drops from .67643 to .33668 TV under exact supervision. A constant reaches .33688. | D `paired-summary.json` and S `summary/readout/pre/distill`, 24 adaptation seeds | Training constants assume full targets. Comparisons with sampled training use different information. |
| A2 | Pretrained Q/V exact reassignment gain .00909 versus .09734 for the random transformer. | D `diagnostics/attention.json`, S `paired_tv`, 12 paired fits | Single random backbone. Ordering changes under paraphrases. |
| A3 | Feature probe .12494 ordinary and .43456 shifted. Numeric ridge .11142 and .13906. | D `diagnostics/ridge.json` and S `summary/ridge` keys, same 24 paired observations | One deterministic fit per probe. New prior and copy strength changed together. |
| A4 | Pretrained Q/V Hellinger has lower ordinary TV than matched entropy. Direct risk error does not follow the ranking. | D `diagnostics/attention.json` and `consolidated/comparisons.csv`, 12 fits, also 50-step control | Equal draw counts need not match unique scores or time. Differences conditional on protocol. |
| T1 | Known-prior adjustment reduces rare-mass MAE for numerical Hellinger. | D `diagnostics/prior.json`, 864 diagnostic rows across methods, 24 fitted seeds per arm | Retrospective. Assumes invariant conditional likelihood. |
| T2 | Covering the rare class does not guarantee low error. | D `rare/metrics.json` and `rare/trial-summaries.jsonl.gz`, 10,464 rows including repeated forecasts | Performance depends on mass, estimator and score budget. |
| S1 | One million states still permit inexpensive exact marginalization. | D `scale/classical.json`, `scale/registry.json` and 240 prediction files, 12 fits per cell | Fixed low-width graph and a single dense timing at largest size. |
| S2 | Passive nonidentification persists. Exact inference can still err under omitted laws. | D `rare/failure.json`, constructed distributions | Depends on observation and decision interface. |
| V1 | 1,431 CPU entries inventoried. Original notebook and staged offline CPU checks pass. | `consolidated/registry.jsonl`, `consolidated/measurement.json`, `integration/cpu-v1/notebook.json`, `integration/qwen/verification.json` | Registry includes profiles, never 1,431 independent tests. No accelerator result. |
| V2 | Four proposed training plans with bounded compute. | `integration/qwen/{A,B,C,PLUS}.json`, [GPU protocol](GPU_PROTOCOL.md) | Estimates and CPU plan previews only. Hardware and budget review pending. |

Evidence ancestry and unresolved access are recorded in [the manifest](CONTINUATION_MANIFEST.json). File membership and exact bytes are fixed by [the inventory](SHA256SUMS).
