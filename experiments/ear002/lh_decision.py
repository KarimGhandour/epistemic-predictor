"""Secondary exact controls using the frozen finite worlds."""

import numpy as np

from experiments.ear002.lh2 import run
from experiments.ear002.lh_aux import game, robust


def secondary(s):
    rows = []
    for accuracy in (0.5, 0.85):
        gains = game(accuracy)
        a = gains[:, :2]
        w = robust(a)
        # In this symmetric game model-specific maxima coincide.
        assert np.allclose(a.max(0), 0.28)
        rows.append(
            [gains[np.argmax(a @ [p, 1 - p])] for p in (0.5, 0.95)]
            + [w @ gains, robust(gains) @ gains]
        )
    states = []
    for fuel in range(4, 11):
        depth = np.arange(7)
        crossing = depth >= 3
        actual = 2 * depth > fuel
        risk = np.where(actual, 1.0, 0.15 * crossing)
        policies = []
        for return_cost in (0, 1):
            failure = depth * (1 + return_cost) > fuel
            predicted = np.where(failure, 1.0, 0.01 * crossing)
            for penalty in (0.5, 2.0):
                policies.append(np.argmax(depth / 6 - penalty * predicted))
        policies.append(fuel // 2)
        states.append(
            [
                [k, actual[k], risk[k], k / 6 - 0.5 * risk[k], k < 6 and not actual[6]]
                for k in policies
            ]
        )
    return dict(values=rows, resource=states)


if __name__ == "__main__":
    run(secondary, 0, 1, "results/OPEN-WORLD-001/secondary")
