# Failure atlas

These are selected examples from zero-indexed [archives](../../results/EAR-002/ea007e/). Aggregate estimates appear separately. A simulator can expose the answer for evaluation even when a learner cannot see it.

|Location|What to inspect|
|---|---|
|measurement, S0_0_16|Full coupling .05201 versus ridge .08668. Cutting lost a small amount of useful information (.05236).|
|measurement, S2_0_16|Full .42650, cut .29804, anchor prevalence .21258. Removing prediction-time exposure mattered more than the feedback cut.|
|measurement, S7_1_16|Full .43820, cut .44870. Even the direction of a partial remedy can change.|
|criticism, K3 stream 0|Targeted check alarmed at 16. The primary bit was 0, truth and independent reading 1. A routine calibration stream has no access to this discrepancy.|
|criticism, K5 stream 0|The targeted classical test alarmed by 32 on a nuisance change. Both readings agreed with truth. Deferral sacrifices the correct answer.|
|criticism, K4 stream 0|Truth 1 with two zeros and no targeted alarm through 128. Under the nominal model, the first zero raises belief in state 0 from .5 to .9 while the decision is wrong. The identical observable history is possible under a correct model.|
|criticism, K6 stream 12|Two erroneous zeros. The first alarm at 128 arrives after the decision and the purchased second bit duplicates the error.|
|criticism, K7 stream 2|Alarm at 64. The wrong primary 1 is replaced by the correct 0 when the independent channel is bought.|
|cube, base case 1|The reversed standard reads 0. Robust queries 10, 3, 1 and correctly selects class 0. Nominal queries 2, 5, 4 and guesses 4.|
|cube, expensive case 0|Frozen queries 10, 3, 4 then guesses 3 for class 4, net −.42. Immediate default earns .18, as does the adapted ARED-inspired tree.|
|factorial, changed prices|The same fitted class frequencies support switching from exploration to default without additional labels. The full-information reward table permits exactly the same adaptation.|
