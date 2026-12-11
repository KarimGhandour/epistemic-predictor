"""Archive the exact EA-006D identification ladder and its independent checks."""

import time
from pathlib import Path

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_identification import population_reference
from experiments.ear002.run_ea005c import metadata

if __name__ == "__main__":
    wall, cpu = time.perf_counter(), time.process_time()
    result = population_reference()
    atomic_write_json(Path("results/EAR-002/ea006d/identification.json"), {**result, "resources": metadata(wall, cpu)})
    print(f"Verified {result['lp_feasibility_checks']} constrained feasibility checks and population aliases.")
