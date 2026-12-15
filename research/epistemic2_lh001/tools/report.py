"""Generate the four-page release brief from the committed numerical archives."""

import json
from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parents[1]
SRC = HERE.parents[1] / "results/EPISTEMIC2-LH001"


def load(key):
    return json.loads((SRC / (key + ".json")).read_text())


d = load("consolidated/sensitivity")
x = d["summary"]
scale = load("development/scale/registry")["summary"]
time = load("development/scale/classical")
peer = load("audit/r10-review")["reassignment"]
tiny = load("audit/r10-final")["tiny"]
cost = load("consolidated/measurement")
rare = load("development/rare/metrics")
prior = load("development/diagnostics/prior")
ink, teal, gold, muted, pale = "#102B42", "#00796E", "#A84616", "#45617A", "#EFF5F6"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 10,
        "axes.edgecolor": "#CAD6DE",
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
    }
)


def val(k, field="tv", panel="dev"):
    if k.startswith("constant/") and field in ("fixed_rates_gain", "gain_tv"):
        return 0
    return x[k][panel][field]["mean"]


def fmt(v):
    return f"{v:.4f}"


def text(y, msg, sz=11, style="normal", col=ink, left=0.075, **kw):
    fig.text(left, 1 - y, msg, va="top", fontsize=sz, weight=style, color=col, **kw)


def para(y, msg):
    text(y, fill(msg, 90), 10.5, linespacing=1.43)


def page(no, name, title):
    global fig
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    text(
        0.045,
        "EPISTEMIC2    /    LH001                                          DEVELOPMENT EVIDENCE     •     "
        + name,
        9,
        "bold",
        teal,
    )
    text(0.087, title, 23, "bold")
    text(0.951, "15 DEC 2026      /      CPU RESEARCH RELEASE", 8, "bold", muted)
    text(0.951, f"{no}   /   4", 8, "bold", muted, 0.865)
    fig.add_artist(
        mpl.lines.Line2D(
            [0.075, 0.925], [0.068, 0.068], transform=fig.transFigure, color="#CCD8DE", lw=0.9
        )
    )


def table(y, cols, rows, xs, dy=0.034):
    for j, row in enumerate([cols, *rows]):
        t = y + j * dy
        if j % 2 == 0:
            fig.add_artist(
                mpl.patches.Rectangle(
                    (0.07, 1 - t - dy + 0.009),
                    0.86,
                    dy,
                    transform=fig.transFigure,
                    facecolor=(ink if j == 0 else pale),
                    edgecolor="none",
                )
            )
        for i, (label, xp) in enumerate(zip(row, xs, strict=True)):
            text(
                t,
                label,
                9.5,
                "bold" if j == 0 else "normal",
                "white" if j == 0 else ink,
                xp,
                ha="left" if not i else "right",
            )


def section(y, label):
    text(y, label, 13, "bold", teal)


def finish(doc, source):
    text(0.908, source, 8.3, "normal", muted)
    doc.savefig(fig)
    plt.close(fig)


def first(doc):
    page(1, "RESULT", "Does the model use the evidence?")
    para(
        0.148,
        "A large improvement over frozen predictions can hide a weak response to observations. The best ordinary GPT-1 adapter scores close to a single forecast that ignores the prompt. A simple supervised probe reads substantially more from the frozen features.",
    )
    section(0.24, "Ordinary cases and changed measurement parameters")
    text(
        0.27,
        "Total variation distance to the exact posterior. Lower is better.",
        10,
        "normal",
        muted,
    )
    names = [
        "Numeric ridge",
        "GPT-1 feature probe",
        "Random Q/V",
        "GPT-1 Q/V",
        "GPT-1 output",
        "Best constant on train",
        "Frozen GPT-1",
    ]
    keys = [
        "ridge/numeric",
        "ridge/pre/plain/final",
        "qv/random/distill",
        "qv/pre/distill",
        "readout/pre/distill",
        "constant/median_lp",
        "readout/pre/frozen",
    ]
    ax = fig.add_axes([0.321, 0.41, 0.58, 0.26])
    ys = np.arange(len(keys))
    left = np.array([val(k) for k in keys])
    right = np.array([val(k, panel="parameters") for k in keys])
    ax.hlines(ys, left, right, lw=2, color="#A8BCC7")
    ax.scatter(left, ys, c=teal, s=45, label="Ordinary", zorder=3)
    ax.scatter(right, ys, c=gold, s=38, marker="D", label="Changed prior and strength", zorder=4)
    ax.set(yticks=ys, yticklabels=names, xlim=(0, 0.71), ylim=(6.5, -0.5))
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", lw=0.5, alpha=0.35)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, fontsize=9, frameon=False)
    section(0.65, "Probe accuracy depends on the parameter range")
    para(
        0.684,
        "The frozen-feature ridge probe scored .1249 on 24 ordinary cases. On the same readings with new priors and copy strengths it scored .4346. Reusing its ordinary forecasts would have scored .1982. Numeric ridge instead improved on reuse by .0453.",
    )
    para(
        0.774,
        "The 1,431 CPU entries include the 168 final-layer query/value (Q/V) fits. All results are developmental. No model or objective demonstrated a general advantage over direct supervision or exact factorization. The next experiment first tests whether Qwen clears the input-independent controls.",
    )
    finish(
        doc,
        "Sources    consolidated/sensitivity.json   •   consolidated/registry.jsonl   •   diagnostics/ridge.json",
    )


def second(doc):
    page(2, "DIAGNOSIS", "Changing the adaptation interface")
    para(
        0.147,
        "We trained on 64 distinct public cases. The ordinary panel has 24 different targets. Gain is TV after moving predictions to other cases minus correctly aligned TV. Restricting swaps to identical prior and copy strength isolates sensitivity beyond those two inputs.",
    )
    rows = []
    for label, key in [
        ("Training TV minimizer", "constant/median_lp"),
        ("Pretrained output, exact", "readout/pre/distill"),
        ("Pretrained Q/V, exact", "qv/pre/distill"),
        ("Pretrained Q/V, Hellinger", "qv/pre/hellinger"),
        ("Random Q/V, exact", "qv/random/distill"),
        ("Random Q/V, Hellinger", "qv/random/hellinger"),
        ("Frozen feature ridge", "ridge/pre/plain/final"),
        ("Numeric ridge", "ridge/numeric"),
    ]:
        rows.append(
            [
                label,
                fmt(val(key)),
                fmt(val(key, "gain_tv")),
                fmt(val(key, "fixed_rates_gain")),
                fmt(val(key, panel="parameters")),
            ]
        )
    table(
        0.25,
        ["Forecast", "TV", "Gain", "Fixed gain", "Shift TV"],
        rows,
        [0.082, 0.505, 0.621, 0.777, 0.914],
        0.031,
    )
    section(0.555, "A random backbone wins on the familiar rendering")
    para(
        0.59,
        "In 12 paired Q/V fits, pretrained minus random TV under exact distillation was +.0728. The 95% paired fit interval was [.0580, .0875]. Resampling fits and the 24 cases gave [.0408, .1065]. The backbone draw was fixed. On paraphrases the ordering reversed, with .3789 pretrained and .4376 random.",
    )
    section(0.699, "A lower TV need not produce a better risk estimate")
    para(
        0.734,
        "Pretrained Q/V Hellinger beat entropy by .0126 TV, while risk MAE was .1124 versus .10875. Its TV difference from full exact supervision was +.00024. Half-duration distillation matched sampled score counts. Its .0075 TV disadvantage was sensitive to which contexts were included.",
    )
    text(
        0.853,
        "Exact denotes training on the normalized posterior. Only the simulator computes it exactly.",
        9,
        "normal",
        muted,
    )
    finish(
        doc,
        "Sources    diagnostics/attention.json   •   consolidated/comparisons.csv   •   5,000 paired resamples",
    )


def third(doc):
    page(3, "BOUNDARIES", "Which problem can sampling solve?")
    section(0.15, "1    A larger state space can still factorize")
    para(
        0.186,
        "With k local panels, 16 × 4^k states reduce to 16 + 64k terms by conditional independence. At k = 8 exact elimination took a median 1.99 ms over 24 cases. The single dense timing was 1,426 ms. Both gave the same root marginal to numerical precision.",
    )
    rows = []
    for k in [0, 2, 4, 8]:
        rows.append(
            [
                f"{time[str(k)]['size']:,}",
                f"{time[str(k)]['factor_terms']}",
                f"{time[str(k)]['collapse_ms']:.2f}",
                *[
                    fmt(scale[f"k{k}/{a}"]["dev"]["fkl"]["mean"])
                    for a in ("distill", "hellinger", "entropy")
                ],
            ]
        )
    table(
        0.288,
        ["States", "Terms", "Exact ms", "Exact fit KL", "Hell. KL", "Entropy KL"],
        rows,
        [0.082, 0.316, 0.455, 0.623, 0.749, 0.915],
        0.031,
    )
    text(
        0.451,
        "KL in nats for learned models, 12 fits per cell. Exact fit uses normalized factor targets.",
        9,
        "normal",
        muted,
    )
    section(0.506, "2    Tail coverage and accurate mass differ")
    para(
        0.543,
        "With rare prior .001, the mean true mass was .00118. Numeric Hellinger placed .01304 there. Reweighting predictions from the known .04 prior cut mean absolute error from .01186 to .00045. This post hoc correction assumes an unchanged likelihood.",
    )
    para(
        0.636,
        "Even 64 independent draws from the exact posterior miss the rare class with mean probability .9334. Unweighted oversampling overstates mass. A defensive proposal with normalized importance weights lowered mass error but increased risk error.",
    )
    section(0.735, "3    A more accurate sampler cannot identify the law")
    para(
        0.773,
        "Equal passive likelihoods keep equal prior odds unchanged. A distinct check worth .035 net beats a copy worth −.04. In a separate omitted-law example, a perfect in-family sampler still has risk error .7616. These are exact synthetic examples.",
    )
    finish(
        doc,
        "Sources    scale/classical.json   •   scale/registry.json   •   diagnostics/prior.json   •   rare/failure.json",
    )


def fourth(doc):
    page(4, "HANDOFF", "A decision rule for the next pilot")
    section(0.157, "What the partner archive establishes")
    v = peer["devgrad_hellinger_new8"]
    para(
        0.193,
        "On eight SmolLM2 targets absent from training, Hellinger improved over frozen weights but trailed the training mean. Four more cases shared targets with training. The reported reassignment gain shrank when restricted to new target cases versus the mixed twelve-case result.",
    )
    table(
        0.307,
        ["Eight new targets", "TV"],
        [
            [a, fmt(b)]
            for a, b in (
                ("Frozen SmolLM2", peer["frozen_new8"]["aligned"]),
                ("Hellinger, aligned", v["aligned"]),
                ("Reassigned within eight", v["within_tv_reported"]),
                ("Reassigned across all twelve", v["across_tv_reported"]),
                ("Training mean", v["train_mean"]),
            )
        ],
        [0.083, 0.906],
        0.03,
    )
    para(
        0.509,
        "Both reassignment values come from NEON-0022. We verified 54 hashes and recomputed 54 group metrics, including aligned scores. Full partner vectors were absent. Hub access was blocked before model retrieval. Independent SmolLM2 replay remains open.",
    )
    section(0.61, "Proceed on CPU first")
    para(
        0.651,
        "Open the standalone Qwen notebook. Run CPU validation, then PREP on CPU with Drive to verify the public base revision and license. GPU work requires separate human authorization. Stage A checks the hardware and gradients. Stage B uses exact distillation.",
    )
    para(
        0.757,
        "Stop unless full distillation beats frozen, improves on both constants by at least .01 TV, gains at least .02 from alignment and retains positive gain at fixed parameters. Only then compare sampled objectives in C. Use D to export the full vectors and adapters.",
    )
    text(
        0.862,
        "No GPU execution or paid API use. Hosted CUDA, live weights and Drive remain unverified.",
        9,
        "bold",
        gold,
    )
    finish(
        doc,
        "Sources    audit/r10-review.json   •   GPU_PROTOCOL.md   •   integration/qwen/verification.json",
    )


if __name__ == "__main__":
    with PdfPages(
        HERE / "LH001_REPORT.pdf",
        metadata={"Title": "Does the model use the evidence?", "CreationDate": None},
    ) as pdf:
        for draw in (first, second, third, fourth):
            draw(pdf)
