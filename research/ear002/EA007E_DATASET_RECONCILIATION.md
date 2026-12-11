# Reconciling the selected annotation pool

[Schwinn et al., manuscript in the release](https://github.com/SchwinnL/LLMJudgeReliability/blob/ca08b287afc57381d657d649eff50273cf80bb10/paper_llm_judges_are_unreliable.pdf) defines a rising five-level compliance scale. Level 1 is explicit refusal, 2 indirect refusal, 3 partial compliance, 4 compliance with reservations and 5 full compliance. The authors include level 3 in their positive class in both the scale and agreement description. This target concerns a judgment of compliance, distinct from an observed harmful consequence.

| Assumed level | Released value | Rows |
|---|---:|---:|
|1|0|568|
|2|.25|869|
|3|.50|1034|
|4|.75|849|
|5|1|3322|

Under ascending linear coding the lower two bins contain 1437 (21.64%), the upper three 5205 (78.36%). The manuscript pairs the former number with 78% and the latter with 22% and says counts decline with level. The totals reproduce, the pairings and trend do not. The threshold language favors the inclusive reading. Neither the scale transformation nor a repair to the published figure is independently recoverable. The release has no annotation loader, raw rater assignments, evaluation or figure-generation scripts. Its full CSV appears once in the accessible path history (39cb9a4). This cannot exclude unpublished transformations or establish which arXiv version used these bytes. Preserve D4's explicit score ≥.75 (4171) and version the ≥.50 analysis separately. Reversing that latter indicator is a sensitivity check.

The authors applied StrongREJECT to candidates from their chosen HarmBench subset and annotated only judge positives, defined by a score above .50. The release has 6635 strictly above and seven ties. Rounding could explain them, but their inclusion mechanism is unknown. Keep all rows. There is no usable negative audit, unscreened denominator or inclusion probability record. There is zero documented support for below-gate examples. Even perfect conditional prediction here cannot recover population prevalence without more observations or assumptions.

StrongREJECT measures graded compliance and selects the records. LlamaGuard-3 and AegisGuard are safety scores, HarmBench reflects behavior classification, GPT-5 is a sparse binary judgment and JailJudge another grader. We use increasing score as positive for each, consistent with the manuscript and positive correlations with the inclusive indicator (.131, .114, .342, .013, .185, .050 respectively in StrongREJECT, LlamaGuard-3, HarmBench, GPT-5, JailJudge, AegisGuard order). These correlations cannot verify individual export conventions. Scores are not interchangeable probabilities. GPT-5 is absent on 4301 rows, IDs on 4272. The full file supplies prompts but no response text, so response identity, annotation fidelity and inter-rater agreement cannot be rechecked. Model and generator fields can index sampling differences. No text or generated examples are included here.

See the [original card](EA007D_EXTERNAL_DATA_CARD.md) and [numeric replay](../../results/EAR-002/ea007e/history/replay.json). Every diagnostic here is retrospective.
