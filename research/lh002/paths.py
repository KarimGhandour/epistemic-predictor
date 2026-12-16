"""Post-selection trajectory audit. Evaluation never feeds back into fitting."""

import time
from multiprocessing import get_context

import numpy as np
from optim import d, n, out, scores


def audit(arg):
    s, h = arg
    start = time.process_time()
    truth = n.NOESIS0_TRUE_HIGH_SNR if h else d.TRUE
    _, u, y = d.generate(np.random.default_rng(s), 1536, 8, "id", truth)
    _, a, b = d.generate(np.random.default_rng(991000 + s * 101), 384, 8, "id", truth)
    c = d.obs_counts(b)
    p, r, _ = d.predict(truth, a, c, 4)
    traces = np.load(out / f"trace{s}-{h}.npz")
    w = traces["D0"][0, 1:]
    matched = []
    obs = d.obs_counts(y)
    for row in traces["D0"][:-1]:
        nxt, ll = n.em_step(w, u, obs)
        matched.append(max(abs(ll - row[0]), max(abs(row[1:] - w))))
        w = nxt
    res = {}
    for name in traces:
        rows = []
        for row in traces[name]:
            w = n._canonicalize_label_polarity(row[-9:])
            q, z, ll = d.predict(w, a, c, 4)
            rows.append([max(abs(w - truth)), scores(p, q)["kl"], scores(r, z)["kl"], ll.mean()])
        res[name] = rows
    np.savez_compressed(out / f"metrics{s}-{h}.npz", paired=matched, **res)
    print(s, h, max(matched), time.process_time() - start, flush=True)


if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        pool.map(audit, [(s, h) for h in range(2) for s in [11, 19, 23, 29, 31, 43]], chunksize=1)
