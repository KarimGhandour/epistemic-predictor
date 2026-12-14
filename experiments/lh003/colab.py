"""Build a private, default-off companion from the unmodified v3 standalone."""

import ast
import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from experiments.lh003.receipt import digest

SRC = Path("notebooks/EPISTEMIC_Confirmatory_Standalone.ipynb")
SHA = "1e9404a814991103e9cabe517e48d580217f5c4f00407dcdc77d08c9588dc902"
PIN = "34f23edbad610d13c41d1e7d0c85c4ecf42b672f"
BLOB = "a5a40efca44b63745951e988f1c0143a9f070be2bfbb4ff653433eb0731f617f"


def audit():
    if digest(SRC) != SHA:
        raise ValueError("Standalone has changed")
    notebook = json.loads(SRC.read_text())
    archive = base64.b64decode(
        ast.literal_eval(ast.parse("".join(notebook["cells"][3]["source"])).body[0].value)
    )
    if hashlib.sha256(archive).hexdigest() != BLOB:
        raise ValueError("Unexpected payload")
    entries = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as src:
        for member in src.getmembers():
            if (
                not member.isfile()
                or ".." in Path(member.name).parts
                or Path(member.name).is_absolute()
            ):
                raise ValueError(member.name)
            content = src.extractfile(member).read()
            if content != subprocess.check_output(["git", "show", PIN + ":" + member.name]):
                raise ValueError(member.name)
            entries[member.name] = hashlib.sha256(content).hexdigest()
    if len(entries) != 84:
        raise ValueError("release file count")
    return notebook, entries


MANAGER = """
import yaml
from time import monotonic
config=yaml.safe_load((WORK_DIR/"configs/confirmatory_v3.yaml").read_text())
DRIVE_READY=False
if RELEASE_LOCKED_CONFIRMATORY:
    if not PRE_INSTALL_CUDA or not PI_CONFIRMS_NO_OTHER_RUN:
        raise RuntimeError("Require GPU and PI check for earlier or concurrent pools.")
    if not LOCKED_RELEASE_TOKEN or LOCKED_RELEASE_TOKEN!=config["locked_release_guard"]["required_env_value"]:
        raise PermissionError("Provide the frozen release variable independently. No execution.")
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_READY=True
    vault=Path(DRIVE_EXPORT_DIR)
    if (vault / f"ckpt_{PINNED_COMMIT[:10]}").exists() or list(vault.glob("*LOCKED*.zip")):
        raise RuntimeError("Prior standalone artifacts found. Stop for PI reconciliation.")
    CKPT_ROOT=vault/("verified_"+PINNED_COMMIT[:10])
else:
    CKPT_ROOT=WORK_DIR.parent/"dev_receipts"
identity=dict(pin=PINNED_COMMIT,payload=EXPECTED_PAYLOAD_SHA256,config=cfg_sha,
              locked=RELEASE_LOCKED_CONFIRMATORY,override=DEVICE_OVERRIDE,
              hardware={k:hw[k] for k in ("torch_version","cuda_version","gpu_name","python")},
              dependencies={k:importlib.metadata.version(k) for k in ("scipy","numpy","pandas","pyyaml")})
manager=StageStore(CKPT_ROOT,WORK_DIR/"results",identity)
stage_state=manager.state

def run_stage(stage_name,cmd,extra_env=None):
    if stage_name.startswith("locked_") or stage_name=="analyze_locked_confirmatory":
        if not RELEASE_LOCKED_CONFIRMATORY or not DRIVE_READY or not PI_CONFIRMS_NO_OTHER_RUN:
            raise PermissionError("Locked stage unavailable")
    if not manager.begin(stage_name):
        print("Hash-verified skip",stage_name)
        return True
    env=dict(os.environ,PYTHONPATH=f"{WORK_DIR}:{WORK_DIR / 'src'}",PYTHONUNBUFFERED="1",
             MPLBACKEND="Agg",NVIDIA_TF32_OVERRIDE="0")
    env.pop("EPISTEMIC_LOCKED_RELEASE_TOKEN",None)
    env.update(extra_env or {})
    start=monotonic()
    if run_stream(cmd,env=env,cwd=WORK_DIR)!=0:
        raise RuntimeError("Stage failed. Preserve checkpoint and consult PI.")
    if stage_name.startswith("locked_confirmatory_pool_"):
        i=int(stage_name.split("_")[-1])
        check_pool(WORK_DIR/f"results/CONFIRMATORY-003-LOCKED/pool_{i}",i,
                   "locked-confirmatory",cfg_sha,config,SELECTED_DEVICE)
    if stage_name=="confirmatory_dev_smoke":
        check_pool(WORK_DIR/"results/DEV-SMOKE-CONFIRMATORY-V3/pool_0",0,
                   "dev-smoke",cfg_sha,config,SELECTED_DEVICE)
    manager.finish(stage_name,monotonic()-start,datetime.now(timezone.utc).isoformat())
    return True
"""


def build(out):
    notebook, entries = audit()
    cells = notebook["cells"]

    def source(i):
        return "".join(cells[i]["source"])

    def put(i, s):
        if i:
            compile(s, str(i), "exec")
        cells[i]["source"] = s.splitlines(keepends=True)

    put(
        0,
        """# Guarded v3.1 companion · development only by default
Derived from the historical standalone with the same frozen payload. Run on a fresh kernel. Do not run locked pools until the PI has ruled out prior or concurrent execution and supplied both explicit controls. Use the same Drive and hardware on resume. Any interrupted stage requires human reconciliation before retry. No output here is confirmatory without the full three-pool run. See the LH003 handoff.""",
    )
    put(
        1,
        source(1).split("# Authorized")[0]
        + """
import os, tempfile
from pathlib import Path
RELEASE_LOCKED_CONFIRMATORY = False
PI_CONFIRMS_NO_OTHER_RUN = False
LOCKED_RELEASE_TOKEN = os.environ.get("EPISTEMIC_LOCKED_RELEASE_TOKEN")
DEVICE_OVERRIDE="auto"
DRIVE_EXPORT_DIR="/content/drive/MyDrive/epistemic-confirmatory-003-artifacts"
WORK_DIR_PATH=str(Path(tempfile.mkdtemp(prefix="verified_v31_"))/"frozen")
""",
    )
    put(
        4,
        source(4).replace(
            "shutil.rmtree(WORK_DIR)", 'raise FileExistsError("Use a fresh extraction directory.")'
        ),
    )
    put(5, Path(__file__).with_name("receipt.py").read_text() + MANAGER)
    put(
        8,
        source(8).replace(
            "if not RELEASE_LOCKED_CONFIRMATORY:",
            """if RELEASE_LOCKED_CONFIRMATORY and SELECTED_DEVICE!="cuda":
    raise RuntimeError("Selected device is not CUDA. Stop for review.")
if not RELEASE_LOCKED_CONFIRMATORY:""",
        ),
    )
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None
    out.write_text(json.dumps(notebook, indent=1) + "\n")
    return dict(original=SHA, payload=BLOB, pin=PIN, files=entries, companion=digest(out))


if __name__ == "__main__":
    report = build(Path(sys.argv[1]))
    print(json.dumps(report, indent=2))
