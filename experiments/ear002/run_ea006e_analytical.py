"""Archive exact finite epistemic-feedback calculations."""

import time
from pathlib import Path

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006e_feedback import reference
from experiments.ear002.run_ea005c import metadata

if __name__ == "__main__":
    clock, cpu = time.perf_counter(), time.process_time()
    result = reference()
    atomic_write_json(Path("results/EAR-002/ea006e/feedback_reference.json"),
                      {**result, "resources": metadata(clock, cpu)})
    for condition, rows in result["panels"].items():
        print(condition, {key: round(value["terminal_mean_risk"], 5) for key, value in rows.items()})
