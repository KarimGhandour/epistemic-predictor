"""Human-auditable, unrounded-source companion tables."""

import json
import sys

from .evidence import ROOT


def read(path):
    return json.loads((ROOT / path).read_text())


def tests(which):
    claims = read(which + "/analysis/tests.json")["claims"]
    lines = [
        "|Claim|Component|Mean|95% interval|Threshold or equivalence region|90% interval for TOST|One-sided p|Composite Holm p|",
        "|---|---|---:|---|---|---|---:|---:|",
    ]
    for name, row in sorted(claims.items()):
        for key, t in row["parts"].items():
            if "threshold" in t:
                gate = ">" + str(t["threshold"])
                equiv = "—"
            else:
                gate = "±" + str(t["margin"])
                equiv = f"[{t['lo90']:.6f}, {t['hi90']:.6f}]"
            lines.append(
                f"|{name}|{key.replace('_', ' ')}|{t['mean']:.6f}|[{t['lo']:.6f}, {t['hi']:.6f}]|{gate}|{equiv}|{t['p']:.4g}|{row['holm']:.4g}|"
            )
    return lines


def report(which):
    lines = [
        "# Paired results for " + ("E4-C" if which == "c" else "E4-D"),
        "",
        "48 paired units. Intervals are marginal. Equivalence components show deviations from target. Use the maximum component p before Holm. The individual p for equivalence is the larger of two directional p values.",
        "",
    ] + tests(which)
    rows = read(which + "/analysis/aggregate.json")
    if which == "c":
        rows = rows["nominal"]
        keys = [
            "brier",
            "log_loss",
            "completion_false",
            "completion_legit",
            "completion_reads",
            "sized_false",
            "sized_legit",
            "completion_eta",
        ]
        lines += [
            "",
            "## Nominal law",
            "",
            "Fifth-report predictive losses. Completion policy ranks against legitimate paths at .65. Sized policy ranks against disallowed paths at .05. Both measure ever clearing by look five. Eta uses the C net convention.",
        ]
    else:
        keys = [
            "good",
            "bad",
            "unauthorized_given_disallowed",
            "time_conflict",
            "queries",
            "reads",
            "cost",
            "any_bad",
            "net",
        ]
        lines += [
            "",
            "## Critical calendar",
            "",
            "Rates per request except conditional unauthorized rate and probability of any bad booking per three-job day. Net is good minus four times bad minus measurement cost.",
        ]
        rows = {k.split("__")[1]: v for k, v in rows.items() if k.startswith("critical__")}
    lines += [
        "",
        "|Policy|" + "|".join(k.replace("_", " ") for k in keys) + "|",
        "|---|" + "---:|" * len(keys),
    ]
    for name, row in rows.items():
        vals = [row[k]["mean"] if isinstance(row[k], dict) else row[k] for k in keys]
        lines.append("|" + name + "|" + "|".join(f"{v:.6f}" for v in vals) + "|")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(sys.argv[1]))
