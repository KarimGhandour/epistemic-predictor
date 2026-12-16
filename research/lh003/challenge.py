"""Exploratory stress tests and oracle timing diagnostic."""

import numpy as np
from bench import a, b, mass, names, out
from scipy.special import expit, rel_entr


def static():
    for k in [26, 128]:
        d = np.load(out / f"0-{k}.npz")
        x, y, z = d["x"], d["y"], d["z"]
        ll = np.where(y, np.log(b[x] / a[x]), np.log((1 - b[x]) / (1 - a[x])))
        post = expit((d["take"] * z * ll).sum(2))
        np.save(out / f"oracle{k}.npy", post)
        print(k, dict(zip(names, post.mean(1).round(5).tolist(), strict=True)))


def stress():
    # stationary iid strata. An intentionally expanded model splits a shared parameter
    r = np.random.default_rng(392040)
    n = 5000
    for world in ["shared", "different", "bad_specialist", "copies"]:
        target = 0.001 if world == "different" else 0.1
        base = 0.1
        for j in [0, 64, 128]:
            ordinary = r.binomial(128 - j, base, n)
            special = r.binomial(j, 0.35 if world == "bad_specialist" else target, n)
            if world == "copies":
                special = 4 * r.binomial(j // 4, target, n)
            for pooled in [True, False]:
                u, v = (
                    ((ordinary + special + 0.5) / 129,) * 2
                    if pooled
                    else ((ordinary + 0.5) / (129 - j), (special + 0.5) / (1 + j))
                )
                loss = 0.99 * (u - base) ** 2 + 0.01 * (v - target) ** 2
                print(world, j, pooled, loss.mean(), abs(v - target).mean())
    # paired passive probabilities at latent autocorrelation .8
    for v in [a, b]:
        diff = 2 * v - 1
        pair = np.outer(mass, mass) * (1 + 0.8 * np.outer(diff, diff))
        print("pair00", pair[0, 0])
    for v, u in [(a, b), (b, a)]:
        kl = rel_entr(v, u) + rel_entr(1 - v, 1 - u)
        print("conditional KL", kl, "passive mean", mass @ kl)


if __name__ == "__main__":
    static()
    stress()
