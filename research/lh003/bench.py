import time
from pathlib import Path

import numpy as np
from scipy.special import rel_entr

out = Path(__file__).resolve().parents[2] / "results/lh003"
A = np.array([[361, 19, 19, 1], [1, 19, 19, 361]]) * 100
B = np.array([[36199, 1801, 1801, 199], [1, 1999, 1999, 36001]])
mass = A.sum(0) / 80000
a, b = A[1] / A.sum(0), B[1] / B.sum(0)
names = "period random block novelty entropy disagree fisher pairs query mixed".split()
worlds = "uniform aligned late pulses ramp recur".split()


def update(p, x, y, take):
    l0 = np.where(y, a[x], 1 - a[x])
    l1 = np.where(y, b[x], 1 - b[x])
    return np.where(take, p * l1 / (p * l1 + (1 - p) * l0), p)


def run(k, w, N=512):
    r = np.random.default_rng(746300 + k * 10 + w)
    t = np.arange(512)
    tick = np.arange(k) * 512 // k
    start = [r.integers(128, 384, (N, 1)), 256, 257, 128, 192, 128][w]
    z = np.broadcast_to((t >= start) * 1.0, (N, 512)).copy()
    if w == 3:
        z[:, tick] = 0
    if w == 4:
        z = np.broadcast_to(np.clip((t - 192) / 128, 0, 1), z.shape)
    if w == 5:
        z[:] = (t >= 128) & ((t // 64) % 2 == 0)
    x = r.choice(4, z.shape, p=mass)
    test = r.choice(4, z.shape, p=mass)
    y = r.random(z.shape) < a[x] + z * (b[x] - a[x])
    fixed = np.zeros((4, N, 512), bool)
    fixed[0, :, tick] = True
    fixed[1] = r.random(z.shape).argsort(1) < k
    fixed[2, np.arange(N)[:, None], r.integers(tick, np.r_[tick[1:], 512], (N, k))] = True
    fixed[3] = np.repeat(r.random((N, 256)).argsort(1) < k // 2, 2, axis=1)
    p = np.zeros((10, N))
    left = np.full(p.shape, k)
    history = []
    checks = []
    probs = []
    for j in t:
        p = 0.005 + 0.99 * p
        history.append(p)
        s = x[:, j]
        q = a[s] + p * (b[s] - a[s])
        fisher = (b[s] - a[s]) ** 2 / (q[6] * (1 - q[6]))
        f = left / (512 - j)
        rare = (s == 1) | (s == 2)
        # Adaptive probability proportional to priority relative to the passive mean
        priority = np.stack(
            [
                rare / 0.095,
                4 * q[4] * (1 - q[4]) / 0.1,
                abs(b[s] - a[s]) / (mass @ abs(b - a)),
                fisher / 0.002,
                (s == 0) / mass[0],
                0.5 + 0.5 * (s == 0) / mass[0],
            ]
        )
        ids = [3, 4, 5, 6, 8, 9]
        f[ids] = np.clip(f[ids] * priority, 0, 1)
        f[left == 512 - j] = 1
        f[[0, 1, 2, 7]] = fixed[:, :, j]
        take = r.random(p.shape) < f
        left -= take
        p = update(p, s, y[:, j], take)
        checks.append(take)
        probs.append(f)
    assert not left.any()
    hist = np.stack(history, 2)
    checked = np.stack(checks, 2)
    np.savez_compressed(
        out / f"{w}-{k}.npz",
        x=x,
        y=y,
        test=test,
        z=z,
        p=hist.astype("f4"),
        take=checked,
        prob=np.stack(probs, 2).astype("f4"),
        end=p,
    )


def score(file):
    d = np.load(file)
    p, z = d["p"].astype(float), d["z"]
    active = np.maximum.accumulate(z > 0, axis=1)

    def avg(v):
        return (v * active).sum(-1) / active.sum(-1)

    kl = 0
    for m, low, h in zip(mass, a, b, strict=True):
        v = low + z * (h - low)
        q = low + p * (h - low)
        kl += m * (rel_entr(v, q) + rel_entr(1 - v, 1 - q))
    v = a[0] + z * (b[0] - a[0])
    q = a[0] + p * (b[0] - a[0])
    err = abs(np.log(q / v))
    rare = d["test"] == 0
    take = d["take"] & (d["x"] == 0)
    late = z == 1

    def delay(th):
        hit = (p >= th) & late
        return np.where(hit.any(2), hit.argmax(2), 512) - late.argmax(1)

    def top(loss):
        idx = np.argpartition(q, 255, axis=2)[:, :, :256]
        return np.take_along_axis(loss, idx, 2).mean(2)

    return dict(
        kl=avg(kl),
        log=avg(err),
        absolute=avg(abs(q - v)),
        ten=((err >= np.log(10)) & rare).sum(2),
        accepted=np.broadcast_to(rare.sum(1), p.shape[:2]),
        positives=(take & d["y"]).sum(2),
        queries=take.sum(2),
        detect=delay(0.5),
        correct=delay(0.91),
        end=abs(d["end"] - z[:, -1]),
        half=top(err),
        full=err.mean(2),
        worst=np.maximum.reduce(
            [avg(abs(p - z) * abs(low - h)) for low, h in zip(a, b, strict=True)]
        ),
    )


if __name__ == "__main__":
    start = time.process_time()
    for w in range(6):
        for k in [26, 128]:
            run(k, w)
            np.savez_compressed(out / f"score{w}-{k}.npz", **score(out / f"{w}-{k}.npz"))
    print(time.process_time() - start)
