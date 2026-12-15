"""Repack the published trainer with a runtime-only Colab bootstrap."""

import hashlib
import sys

import nbformat as nb

sys.path.insert(0, "research/epistemic2_lh001/tools")
import build_notebook
import build_qwen

original = build_qwen.PATH
assert hashlib.sha256(original.read_bytes()).hexdigest() == (
    "5465f13e38dcbb5855cca13bd9bfdfb6364597dfdc4fb323567c6235aa24245b"
)
build_notebook.PIN = build_qwen.PIN
digest, payload = build_notebook.package()
book = nb.read(original, as_version=4)
out = original.with_name("EPISTEMIC2_LH001_Qwen_Current.ipynb")
book.metadata.colab.name = out.name
book.cells[0].source = (
    """## Current Colab runtime · Python 3.13 or 3.12
Use the latest runtime. Keep the default CPU check first. This patch overrides the original
protocol's Python 3.12 requirement only. Keep one Python minor version throughout a study.
Use a fresh study name when switching versions. Drive has up to five minutes to mount.
If it times out, reconnect and retry before launching. Never switch to local storage for training.
The isolated CUDA 13.2 build still requires a compatible host driver. Stop on a failed profile.

"""
    + book.cells[0].source
)
setup = book.cells[2]
assert digest in setup.source and payload in setup.source
start = setup.source.index("if sys.version_info")
end = setup.source.index("GPU=STAGE")
setup.source = (
    setup.source[:start]
    + """import platform, sysconfig
abi = sys.implementation.cache_tag
if (abi not in ("cpython-312", "cpython-313") or sys.platform != "linux"
        or platform.machine() != "x86_64" or sysconfig.get_config_var("Py_GIL_DISABLED")):
    raise RuntimeError("Use standard Linux x86-64 CPython 3.13 or 3.12")
print("Kernel", sys.version, abi)
"""
    + setup.source[end:]
)
setup.source = setup.source.replace(
    'drive.mount("/content/drive")',
    """drive.mount("/content/drive", timeout_ms=300000)
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Drive unavailable. Reconnect before continuing.")""",
)
install = book.cells[4]
install.source = install.source.replace('".lh001-"+build', '".lh001-"+abi+"-"+build')
install.source = install.source.replace(
    '            subprocess.run(pip+["install","-q",wheel',
    """            if abi == "cpython-313":
                wheel=wheel.split("#")[0].replace("cp312","cp313")+"#sha256=7e88f63f67b25eb889eda48fe86c3b614f67f22feecdb5841f21799aa6076d4e"
            subprocess.run(pip+["install","-q",wheel""",
)
install.source = install.source.replace('""",build])', '""",build,abi])').replace(
    "for line in Path('experiments",
    """if sys.implementation.cache_tag != sys.argv[2]:
    raise RuntimeError("Worker Python must match the kernel ABI")
import torch, transformers
print('Worker',sys.version,'CUDA build',torch.version.cuda,'Transformers',transformers.__version__)
if sys.argv[1]=='cu132' and torch.version.cuda!='13.2':
    raise RuntimeError("Unexpected CUDA build")
for line in Path('experiments""",
)
assert "7e88f63f" in install.source and "build,abi" in install.source
nb.validate(book)
out.write_text(nb.writes(book) + "\n")
print(digest, hashlib.sha256(out.read_bytes()).hexdigest())
