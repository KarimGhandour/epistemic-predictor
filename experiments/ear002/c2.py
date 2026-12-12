"""Run from root with partner git archive as argv[1], single BLAS thread."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.ear002 import run_ea007d3 as d

rng = np.random.default_rng
out = Path("results/EA007F-C2")


def cross(a, seed):
    r = rng(seed)
    n, m = a.shape
    x = r.multinomial(n, np.ones(n) / n, 4000) / n
    y = r.multinomial(m, np.ones(m) / m, 4000) / m
    z = ((x @ a) * y).sum(1)
    return [a.mean(), *np.quantile(z, [0.025, 0.975])]


def p4(root):
    options = yaml.safe_load((root / "configs/ear002_ea007f.yaml").read_text())[
        "study_f3_operational"
    ]
    base = 9104000
    cal = d.public_panel(base + 5300, 2400, "excluded")
    ev = d.public_panel(base + 8300, 4096, "excluded")
    obs = []
    for i in range(32):
        s = base + 1000 + i * 7
        log, t = d.public_panel(s, 2400, "main")
        model = d.fit_transfer(
            log, d.audited_view(log, t, 0.35, selective=False), d.readings(t, s + 17)
        )
        w = d.prior_weights(int(rng(s + 19).binomial(12, 0.88)), 12)

        def grid(panel, k, i=i, model=model, w=w):
            packet = d.prepare(*panel, model, base + 5500 + i * 13 + k, "excluded")
            return packet, d.estimate_grid(packet, w, options, rng(base + 6000 + i + k))

        packet, raw = grid(cal, 0)
        means = d.grid_means(raw, packet, options, realized=True)
        packet, raw = grid(ev, 2000)
        row = []
        for name in ["bayes", "conservative"]:
            j = d.METHODS.index(name)
            op = d.operating_point(means[j, :, 4], 0.29, secondary=means[j, :, 0])
            assert op["reachable"]
            p = op["upper_probability"]
            row.append(
                sum(
                    weight
                    * d.codes_to_outcome(
                        raw[j, op[key]],
                        packet[4],
                        np.array(options["probe_costs"]),
                        options["verify_cost"],
                    )[:, :7]
                    for weight, key in [(1 - p, "lower_index"), (p, "upper_index")]
                )
            )
        obs.append(row)
        print(i, flush=True)
    a = np.array(obs)
    delta = a[:, 0] - a[:, 1]
    np.savez_compressed(out / "decision.npz", outcomes=a)
    ref = np.load(root / "results/EA-007F/f3_p4_matrix.npz")
    for key, v in [
        ("p4_blocked", delta[:, :, 0].reshape(32, 256, 16).mean(2)),
        ("p4_fit_diff_net", delta[:, :, 4].mean(1)),
        ("p4_fit_diff_h", delta[:, :, 0].mean(1)),
    ]:
        np.testing.assert_allclose(ref[key], v, atol=1e-6, rtol=0)
    return {
        key: [*a[:, :, :, k].mean((0, 2)), *cross(delta[:, :, k], 9311000 + k)]
        for k, key in enumerate(d.OUTCOMES[:7])
    }


def save(name, fn):
    t = time.monotonic()
    result = fn()
    result.update(
        wall=time.monotonic() - t, cpu=time.process_time(), peak_kib=resource.getrusage(0).ru_maxrss
    )
    (out / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    save("p4", lambda: p4(Path(sys.argv[1])))
