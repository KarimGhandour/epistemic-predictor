import numpy as np
from bench import A, B, a, b, out
from scipy.stats import beta


def bounds(s, n, alpha, two):
    tail = alpha / (1 + two)
    lo = np.where((s == 0) | (not two), 0, beta.ppf(tail, s, n - s + 1))
    hi = np.where(s == n, 1, beta.isf(tail, s + 1, n - s))
    return lo, hi


def audit():
    r = np.random.default_rng(841017)
    looks = 2 ** np.arange(12)
    for case in ["old", "new", "tiny", "false", "missing", "copies", "drop", "switch"]:
        rate = {"old": a[0], "tiny": 1e-7}.get(case, b[0])
        truth = np.full(2048, rate)
        if case == "switch":
            truth[:1024] = a[0]
        x = r.random((2000, 2048)) < truth
        if case == "copies":
            x = np.repeat(x[:, :512], 4, axis=1)
        if case == "false":
            x |= r.random(x.shape) < 0.003
        keep = (
            r.random(x.shape) > 0.35
            if case == "missing"
            else ~x
            if case == "drop"
            else np.ones_like(x)
        )
        s = (x & keep).cumsum(1)[:, looks - 1]
        n = keep.cumsum(1)[:, looks - 1]
        saved = dict(s=s, n=n, truth=truth[looks - 1])
        for two in [False, True]:
            for cs in [False, True]:
                alpha = 0.05 / 12 if cs else 0.05
                low, u = bounds(s, n, alpha, two)
                key = ("cs" if cs else "cp") + str(int(two))
                saved[key] = np.stack([low, u])
        np.savez_compressed(out / f"rare-{case}.npz", **saved)
        print(case, "zero", np.mean(s[:, -1] == 0), "positive", s[:, -1].mean())
        for key in ["cp0", "cp1", "cs0", "cs1"]:
            low, u = saved[key]
            ok = (low <= saved["truth"]) & (u >= saved["truth"])
            print(
                key,
                *np.round(
                    [
                        ok[:, 5].mean(),
                        ok[:, -1].mean(),
                        ok.all(1).mean(),
                        (u - low)[:, -1].mean(),
                        (u[:, -1] < 0.001).mean(),
                    ],
                    5,
                ),
            )


def models():
    r = np.random.default_rng(841018)
    for mode, M in enumerate([A, B]):
        for n in [128, 2048]:
            counts = r.multinomial(n, M.ravel() / 80000, size=2000).reshape(-1, 2, 4)
            table = (counts + 0.5) / (counts.sum(2, keepdims=True) + 2)
            # Two binary sensors, saturated conditional tree via chain rule
            tree = table[:, :, :2].sum(2) * (counts[:, :, 0] + 0.5) / (counts[:, :, :2].sum(2) + 1)
            assert np.allclose(tree, table[:, :, 0])
            mean = table[:, :, 3] + table[:, :, 1:3].mean(2)
            rho = np.clip(1 - table[:, :, 1:3].sum(2) / (2 * mean * (1 - mean)), 0, 1)
            copy = (1 - mean) ** 2 + rho * mean * (1 - mean)

            def query(t):
                return t[:, 1] / t.sum(1)

            true = [a, b][mode][0]
            direct = (counts[:, 1, 0] + 0.5) / (counts[:, :, 0].sum(1) + 1)
            odds = (counts * np.log(B / A)).sum((1, 2))
            pred = dict(
                direct=direct,
                joint=query(tree),
                copy=query(copy),
                bank=a[0] + (b[0] - a[0]) / (1 + np.exp(-odds)),
                target=(r.binomial(n, true, 2000) + 0.5) / (n + 1),
            )
            np.savez_compressed(out / f"est{mode}-{n}.npz", counts=counts, **pred)
            for name, v in pred.items():
                print(
                    mode,
                    n,
                    name,
                    abs(v - true).mean(),
                    (abs(np.log(v / true)) >= np.log(10)).mean(),
                )


if __name__ == "__main__":
    audit()
    models()
