"""Check release parity and both wheel selections without Drive, CUDA or network."""

import ast
import hashlib
from pathlib import Path

import nbformat

base = Path("notebooks")
books = [nbformat.read(base / f"EPISTEMIC2_LH001_Qwen_{v}.ipynb", 4) for v in ("Colab", "Current")]
old, new = books
nbformat.validate(new)
assert len(old.cells) == len(new.cells)
assert [i for i, (a, b) in enumerate(zip(old.cells, new.cells, strict=True)) if a != b] == [0, 2, 4]
for c in new.cells:
    if c.cell_type == "code":
        compile(c.source, c.id, "exec")
before, after = (b.cells[2].source for b in books)
assert before.split("if sys.version_info")[0] == after.split("import platform, sysconfig")[0]
assert before.split("HOME=Path")[1] == after.split("HOME=Path")[1]
assert "timeout_ms=300000" in after
assert 'if STAGE!="CPU" and not USE_DRIVE:' in after
# Read just the wheel expression from the bootstrap. No subprocess calls.
nodes = list(ast.walk(ast.parse(new.cells[4].source)))
wheel = next(n for n in nodes if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "wheel")
switch = next(
    n for n in nodes if isinstance(n, ast.If) and ast.unparse(n.test) == "abi == 'cpython-313'"
)
for minor in ("312", "313"):
    scope = {"abi": "cpython-" + minor}
    exec(compile(ast.Module([wheel, switch], type_ignores=[]), "wheel", "exec"), scope)
    url, digest = scope["wheel"].split("#sha256=")
    assert (
        f"cp{minor}-cp{minor}-manylinux_2_28_x86_64.whl" in url and len(bytes.fromhex(digest)) == 32
    )
    print(minor, digest)
assert (
    hashlib.sha256((base / "EPISTEMIC2_LH001_Qwen_Colab.ipynb").read_bytes()).hexdigest()
    == "5465f13e38dcbb5855cca13bd9bfdfb6364597dfdc4fb323567c6235aa24245b"
)
