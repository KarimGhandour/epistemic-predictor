"""Distinguish empirical cutoffs from feasibility in the specified model."""

from epistemic.oversight.stopping import solve

from .evidence import ROOT, dump, receipt


def visit(policy, p, i=0):
    ready, probe, _, more = policy[i]
    if i >= 31:
        assert more < 1e-10
        return ready + 0.2 * probe
    return (
        ready
        + 0.2 * probe
        + more * ((1 - p) * visit(policy, p, 2 * i + 1) + p * visit(policy, p, 2 * i + 2))
    )


def audit():
    out = {}
    for mode in ("matched", "net", "uncapped"):
        rule, s = solve(mode=mode)
        out[mode] = dict(critical=0.2 * visit(rule, 0.8) + 0.8 * visit(rule, 0.05), summary=s)
    return out


if __name__ == "__main__":
    with receipt(
        ROOT / "calendar" / "cap_audit", "secondary population check after NEON-0015"
    ) as path:
        dump(path / "population.json", audit())
