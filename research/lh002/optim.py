"""Replay from root with pinned radar source on PYTHONPATH as neon.py."""

import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, "noesis-0/src")
import core as d
import latent
import neon as n
from run import scores

assert (
    hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest()
    == "d4edba352993236c0aa4b6c5f1ce6547fef3509c564c805b57f22cedc0317ff2"
)
out = Path("results/lh002")


def job(args, size=None):
    s, strong = args
    tick = time.process_time()
    truth = n.NOESIS0_TRUE_HIGH_SNR if strong else d.TRUE

    def data(seed, size, mode):
        x, u, y = d.generate(np.random.default_rng(seed), size, 8, mode, truth)
        for a, b in zip(
            (x, u, y),
            n.generate_noesis0(np.random.default_rng(seed), size, 8, mode, truth),
            strict=True,
        ):
            assert np.array_equal(a, b)
        return u, y, d.obs_counts(y)

    u, y, c = data(s, size or 1536, "id")
    ev = []
    for j, m in enumerate(["id", "composition", "misspecified"]):
        a, _, b = data(991000 + s * 101 + j, 384, m)
        p, r = d.predict(truth, a, b, 4)[:2] if j < 2 else n.enumerate_lag2_oracle(truth, a, b, 4)
        ev.append((a, b, p, r))
    rows = []
    paths = {}

    def record(key, w, ll, reg, stop):
        w = n._canonicalize_label_polarity(w)
        row = dict(
            method=key,
            train=ll,
            score=ll + reg * np.log(w * (1 - w)).sum() / len(u),
            max_error=max(abs(w - truth)),
            w=w.tolist(),
            stop=stop,
        )
        for suffix, (a, b, p, r) in zip(["", "_comp", "_lag"], ev, strict=True):
            q, h, z = d.predict(w, a, b, 4)
            row["kl" + suffix] = scores(p, q)["kl"]
            row["event" + suffix] = scores(r, h)["kl"]
            row["ll" + suffix] = z.mean()
        rows.append(row)

    def optimize(key, start, reg, method="L-BFGS-B"):
        trace = []

        def objective(v):
            w = expit(25 * np.tanh(v / 25))
            P, A, L = d.factors(w, u, c)
            f = d.forward(P, A, L)
            z = np.logaddexp(*f[:, -1].T)
            g = np.exp(f[:, -1] - z[:, None])
            post = [g]
            count = np.zeros((2, 2, 2))
            for i in range(7, 0, -1):
                pair = (
                    np.exp(f[:, i - 1, :, None] + A[:, i] + (L[:, i] - f[:, i])[:, None, :])
                    * g[:, None, :]
                )
                count[1] += np.einsum("ijk,i->jk", pair, u[:, i])
                count[0] += pair.sum(0) - np.einsum("ijk,i->jk", pair, u[:, i])
                g = pair.sum(2)
                post.append(g)
            em = np.einsum("btk,btsv->ksv", np.stack(post[::-1], 1), c)
            cnt = np.vstack([g.sum(0), count.reshape(-1, 2), em.reshape(-1, 2)]) + reg
            grad = (cnt[:, 1] - w * cnt.sum(1)) / len(u)
            loss = -z.mean() - reg * np.log(w * (1 - w)).sum() / len(u)
            trace.append([z.mean(), loss, max(abs(grad)), *w])
            return loss, -grad * (1 - np.tanh(v / 25) ** 2)

        opt = minimize(
            objective,
            25 * np.arctanh(logit(start) / 25),
            jac=True,
            method=method,
            options={"maxiter": 200, "gtol": 1e-8, **({"ftol": 1e-14} if method != "BFGS" else {})},
        )
        w = expit(25 * np.tanh(opt.x / 25))
        paths[key] = trace
        record(key, w, d.predict(w, u, c, 4)[2].mean(), reg, str(opt.message))

    if size:
        optimize("oracle_start", truth, 0)
        np.savez_compressed(out / f"scale{s}-{size}.npz", **paths)
        return dict(seed=s, size=size, cpu=time.process_time() - tick, **rows[0])

    def em(key, start, step, limit, reg=0):
        w = start
        tr = []
        for i in range(limit + 1):
            v, ll = step(w, u, c)
            tr.append([ll, *w])
            if i == 90:
                record(key + "@90", w, ll, reg, "cap")
            if i == limit:
                break
            if reg:
                # Independent posterior counts via finite probability backward pass
                g = d.predict(w, u, c, 4)[0]
                post = np.stack([1 - g, g], 2)
                totals = np.r_[
                    len(u),
                    np.einsum("bti,btk->ik", np.eye(2)[u[:, 1:]], post[:, :-1]).ravel(),
                    np.einsum("btk,btsv->ks", post, c).ravel(),
                ]
                tiny = np.r_[0, np.full(8, 1e-5)]
                v = (v * (totals + 2 * tiny) - tiny + reg) / (totals + 2 * reg)
            w = v
            if key.startswith("N") and i and ll - tr[-2][0] < 1e-8:
                tr.append([step(w, u, c)[1], *w])
                break
        paths[key] = tr
        record(key, w, tr[-1][0], reg, "cap" if i == limit else "increment")
        return tr

    for group, offset, num in [("D", 0, 4), ("N", 1000, 8)]:
        for i, w in enumerate(np.random.default_rng(s + offset).uniform(0.13, 0.87, (num, 9))):
            key = group + str(i)
            v, ll = latent.expected(w, u, c)
            v2, ll2 = n.em_step(w, u, c)
            assert np.allclose(v, v2, atol=1e-12, rtol=0) and abs(ll - ll2) < 1e-12
            tr = em(key, w, latent.expected if group == "D" else n.em_step, 400)
            if i == 0 or group == "D":
                optimize("L" + key, w, 0)
                optimize("R" + key, w, 1)
            if i == 0:
                em("M" + key, w, latent.expected, 400, 1)
            if group == "D":
                optimize("C" + key, np.array(tr[90][1:]), 0)
    winner = max(range(8), key=lambda i: paths["N" + str(i)][-1][0])
    optimize("NC", np.array(paths["N" + str(winner)][-1][1:]), 0)
    spec = n.spectral_3view_init(u, y)
    em("S", spec, n.em_step, 400)
    optimize("LS", spec, 0)
    best = max(
        [r for r in rows if r["method"].startswith("D") and "@" in r["method"]],
        key=lambda r: r["train"],
    )
    if not strong:
        assert np.allclose(best["w"], np.load(f"noesis-0/weights/em-{s}.npz")["hmm"])
    optimize("B", np.array(best["w"]), 0, "BFGS")
    np.savez_compressed(out / f"trace{s}-{strong}.npz", **paths)
    result = dict(
        seed=s,
        strong=strong,
        cpu=time.process_time() - tick,
        rows=rows,
        neon_pre=max(range(8), key=lambda i: paths["N" + str(i)][-2][0]),
    )
    (out / f"opt{s}-{strong}.json").write_text(json.dumps(result, allow_nan=False))
    print(s, strong, result["cpu"], flush=True)


if __name__ == "__main__":
    with get_context("fork").Pool(3) as pool:
        pool.map(job, [(s, h) for h in range(2) for s in [11, 19, 23, 29, 31, 43]], chunksize=1)
