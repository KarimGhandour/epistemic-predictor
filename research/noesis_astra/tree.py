"""Binary rooted trees. The root uses row zero of its conditional."""

import torch as t


def infer(log_t, local, parents):
    # Condition each subtree on its parent. Keep normalized posterior transitions.
    acc = list(local.unbind(1))
    cond = [None] * len(parents)
    for i in reversed(range(len(parents))):
        term = log_t[:, i] + acc[i][:, None, :]
        z = t.logsumexp(term, -1)
        cond[i] = term - z[:, :, None]
        if i:
            j = parents[i]
            acc[j] = acc[j] + z
    return z[:, 0], t.stack(cond, 1)


def marg(q, parents):
    m = [q[:, 0, 0].exp()]
    for i, p in enumerate(parents[1:], 1):
        m.append((m[p][:, :, None] * q[:, i].exp()).sum(1))
    return t.stack(m, 1)


def clamp(x):
    return t.zeros((*x.shape, 2), dtype=t.double).masked_fill(
        (x[:, :, None] >= 0) & (x[:, :, None] != t.arange(2)), -t.inf
    )


def factors(w, u, y, kind):
    # Sensor A exists even when its record is missing.
    pi = w[0].expand(len(u), 1, 2)
    a = w[1:5].view(2, 2)[u[:, 1:]]
    p = t.cat((pi, a), 1)
    trans = t.stack((1 - p, p), -1).log()
    if kind == "joint":
        pair = w[5:].view(2, 4)
    else:
        e = w[5:9].view(2, 2)
        a, b = t.stack((1 - e, e), -1).unbind(1)
        pair = a[:, :, None] * b[:, None, :]
        if kind == "copy":
            pair = (1 - w[9]) * pair + w[9] * t.diag_embed(a)
        pair = pair.flatten(1)
    grid = t.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    match = ((y[:, :, None, :] < 0) | (y[:, :, None, :] == grid)).all(-1)
    return trans, (match.to(w.dtype) @ pair.T).log()


def unpack(v, kind):
    if kind == "joint":
        return t.cat((v[:5].sigmoid(), v[5:].reshape(2, 4).softmax(-1).flatten()))
    return v.sigmoid()


def fit(u, y, x, par, kind, starts, floor=0.0, smooth=False, forced=0):
    def decode(v):
        w = unpack(v, kind)
        if kind == "joint":
            return t.cat([floor + (1 - 2 * floor) * w[:5], floor + (1 - 4 * floor) * w[5:]])
        return floor + (1 - 2 * floor) * w

    history = []
    for init in starts:
        v = init.detach().clone().requires_grad_()
        opt = t.optim.LBFGS([v], max_iter=65, line_search_fn="strong_wolfe", tolerance_change=1e-11)
        labels = clamp(x)

        def obj(v=v, opt=opt, labels=labels):
            opt.zero_grad()
            a, local = factors(decode(v), u, y, kind)
            if forced:
                a = a.clone()
                a[:forced, 0] = 0.0  # known assigned roots clamped by labels
            loss = -infer(a, local + labels, par)[0].mean()
            if smooth:
                prob = decode(v)
                binary = prob[:5] if kind == "joint" else prob
                loss = loss - (prob.log().sum() + (-binary).log1p().sum()) / len(x)
            loss.backward()
            return loss

        first = float(obj().detach())
        opt.step(obj)
        final = float(obj().detach())
        w = decode(v.detach())
        # Choose an orientation only where no verified state fixes it.
        e = w[5:].view(2, 4)[:, 2:].sum(1) if kind == "joint" else w[[5, 7]]
        if (x < 0).all() and e[0] > e[1]:
            w = t.cat(
                (
                    1 - w[[0, 2, 1, 4, 3]],
                    w[5 : 9 if kind != "joint" else 13].reshape(2, -1).flip(0).flatten(),
                    w[9:] if kind == "copy" else w[:0],
                )
            )
        history.append((final, first, w))
    return min(history, key=lambda r: r[0])[2], history
