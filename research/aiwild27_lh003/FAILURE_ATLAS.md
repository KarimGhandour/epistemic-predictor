# Failure atlas

* A staged process can advertise completion before checkpoint bytes arrive. The outside wrapper verifies snapshots first and refuses ambiguous retries.
* Positive likelihood drift under a wrong observation model and actual threshold crossings require separate tests. The old E4 proof omitted the history multiplier. See E4_CORRIGENDUM.md.
* The historical shift changed the task probes while the standard could remain nominal. Lab rematching did not imply autonomous detection.

* C pilot 0, first development pass. Both branches attempted to store their calibration records under the same NPZ keyword. Metrics and checkpoint metadata had been generated and inspected. No prospective executions occurred. Renamed the auxiliary calibration key to bundle_cal and increased the structural EM weight iteration ceiling from 300 to 1,500 after a weight residual of 3.3e−6. Rerun all development draws before any freeze.
