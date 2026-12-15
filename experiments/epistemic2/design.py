"""Fixed development matrices. No generated confirmatory draws."""

import itertools

MAIN = range(710401, 710425)


def paired(rates):
    for seed, kind in itertools.product(MAIN, ("pre", "random", "numeric")):
        info = rates["symbolic" if kind == "numeric" else "gpt"]

        def make(arm, info=info, kind=kind, seed=seed, **kw):
            key = arm if arm in ("distill", "risk") else "hellinger"
            return dict(kind=kind, arm=arm, lr=info[key]["lr"], seed=seed, **kw)

        if seed == MAIN.start and kind != "numeric":
            yield make("frozen", steps=1)
        for arm in ("distill", "risk", "tb", "vargrad", "hellinger", "forward", "entropy", "grpo"):
            yield make(arm)
        yield make("hellinger", temp=1.15, eps=0.05, replay=2, tag="mix")
        yield make("hellinger", group=16, tag="g16")
        if kind != "numeric":
            yield make("distill", style="compact", tag="compact")
            yield make("hellinger", style="compact", tag="compact")
            for arm in ("distill", "hellinger"):
                v = make(arm)
                yield {**v, "kind": kind + "-zero"}
        if kind == "pre":
            yield make("rtb")


def matrix(stage, rates):
    if stage == "paired":
        return list(paired(rates))
    raise ValueError("unknown stage")
