"""Rebuild a standalone parity notebook from two committed, hash-checked sources."""

import hashlib
import sys
from pathlib import Path

import nbformat as nb

sys.path.insert(0, "research/epistemic2_lh001/tools")
import build_notebook as embed

old = Path("notebooks/EPISTEMIC2_LH001_Qwen_Current.ipynb")
assert (
    hashlib.sha256(old.read_bytes()).hexdigest()
    == "d61e4f59a392f80850107253a40c5c6ab27417ec7d22e69e47b6b7e212b314b6"
)
book = nb.read(old, 4)
out = old.with_name("EPISTEMIC2_LH001_Qwen_Parity.ipynb")
book.metadata.colab.name = out.name
embed.PIN = "8ad544cf00954992b04f42c512858b06883bbcab"
old_pin = embed.PIN
sha, payload = embed.package()
embed.PIN = "d93477686f6d116cb5505f95b47351bd070c14b1"
new_sha, new_payload = embed.package()


def edit(i, before, after):
    cell = book.cells[i]
    assert cell.source.count(before) == 1, before[:32]
    cell.source = cell.source.replace(before, after)


edit(0, old_pin, embed.PIN)
edit(
    0,
    "This patch overrides the original\nprotocol's Python 3.12 requirement only.",
    "The prefix parity gate runs before Stage A training.",
)
edit(
    0,
    "# Does Qwen use the observations?",
    """# Qwen rollout parity · new study
The base snapshot and CPU receipt can be reused after validation. Use a new study with RESUME=False.
The patch stores results under MyDrive/EPISTEMIC2-LH001/prefix-v1/STUDY. Keep the old directory intact.
Stage P runs five diagnostic paths on the first Hellinger batch with zero optimizer updates.
It needs its own PI confirmation, one GPU, and up to 180 seconds after setup.
A successful P checks numerical parity only. Stage A repeats the check before training under its own authorization.
Keep B and C blocked until A completes and passes. If P or A fails, keep the failure message and parity JSON.
Use D on CPU for a partial export. Only resume a matching run created by this patch.
""",
)
edit(
    0,
    "| Qualify |",
    "| Parity | P, USE_DRIVE=True, INSTALL_CUDA=True | GPU BF16, cells 1–5, confirm P in 6, inspect 7–8. Stop on failure. |\n| Qualify |",
)
edit(1, '"PREP","A"', '"PREP","P","A"')
edit(1, "qwen-pilot-01", "qwen-parity-01")
edit(1, "A max 600", "P max 180, A max 600")
edit(2, old_pin, embed.PIN)
edit(2, payload, new_payload)
edit(2, sha, new_sha)
edit(2, '"PREP","A"', '"PREP","P","A"')
edit(2, 'GPU=STAGE in ("A"', 'GPU=STAGE in ("P","A"')
edit(2, "ROOT=HOME/STUDY", 'ROOT=HOME/"prefix-v1"/STUDY')
edit(
    12,
    'if STAGE=="D":',
    """if STAGE in ("P","A"):
    for f in sorted((ROOT/STAGE).glob("parity-*.json")):
        report=json.loads(f.read_text())
        print(f,"passed",report["passed"])
        for name in ("legacy","legacy_math","prefix","legacy_fp32_math","prefix_fp32_math"):
            if name in report:
                print(name,"target / behavior",*[report[name][k]["max_abs"] for k in ("target","behavior")])
if STAGE=="D":""",
)
for c in book.cells:
    if c.cell_type == "code":
        compile(c.source, c.id, "exec")
nb.validate(book)
out.write_text(nb.writes(book) + "\n")
print(new_sha, hashlib.sha256(out.read_bytes()).hexdigest())
