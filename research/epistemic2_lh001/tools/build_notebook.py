"""Build the self-contained trainer with source from a clean, pinned Git object."""

import base64
import hashlib
import json
import subprocess
import zlib
from pathlib import Path

import nbformat as nb

PIN = "3e90df564d520407913c1c8317bc9a9e4c620922"
PEER = "6a97706682bfd058f5aca32d70c4511bd5875682"
PATH = Path("notebooks/EPISTEMIC2_LH001_Colab_Trainer.ipynb")


def git(*args):
    return subprocess.check_output(["git", *args]).decode()


def package():
    names = git(
        "ls-tree",
        "-r",
        "--name-only",
        PIN,
        "--",
        "LICENSE",
        "experiments/__init__.py",
        "experiments/epistemic2",
        "tests/epistemic2",
    ).splitlines()
    assert all(item == "LICENSE" or Path(item).suffix in {".py", ".json", ".txt"} for item in names)
    raw = json.dumps(
        {name: git("show", PIN + ":" + name) for name in names},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()
    payload = base64.b64encode(zlib.compress(raw, 9)).decode()
    return hashlib.sha256(raw).hexdigest(), "\n".join(
        payload[i : i + 100] for i in range(0, len(payload), 100)
    )


def build():
    sha, archive = package()
    book = nb.v4.new_notebook()
    book.metadata = dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        language_info=dict(name="python"),
        colab=dict(name=PATH.name, provenance=[]),
    )

    def add(txt, code=False, **meta):
        cell = (nb.v4.new_code_cell if code else nb.v4.new_markdown_cell)(
            txt.strip()
            .replace("@SOURCE@", PIN)
            .replace("@PEER@", PEER)
            .replace("@SHA@", sha)
            .replace("@PAYLOAD@", archive)
        )
        cell["id"] = f"lh001-{len(book.cells):02d}"
        cell["metadata"].update(meta)
        book.cells.append(cell)

    add("""
# Does the posterior respond to the evidence?
**EPISTEMIC2-LH001 · development trainer** · [Inspected source](https://github.com/KarimGhandour/epistemic-predictor/tree/@SOURCE@/experiments/epistemic2) · [Pilot protocol](https://github.com/KarimGhandour/epistemic-predictor/blob/research/epistemic2-lh001/research/epistemic2_lh001/GPU_PROTOCOL.md)

Start with **Runtime → Change runtime type → CPU**. Run all with the defaults. The first run installs an isolated Python environment and fits tiny fixtures. Opening the file starts nothing. No credentials are required. All output probabilities are conditional on a 16-terminal grammar.

| Mode | What runs | Required before execution |
|---|---|---|
| A | Offline tiny Qwen2 fixture, all ten objectives, probability and restart tests | Default. Packages may need downloading once |
| B | Four CPU updates per fitted arm on GPT-1 or SmolLM2 | Set `CPU_OPT_IN`. GPT-1 uses about 0.5 GB of pinned downloads plus local caches. SmolLM2 needs public Hub access |
| C | Qwen2.5-0.5B profile or one integration seed | CPU compatibility receipt, human review and separate resource approval for each stage |
| D | Six paired development seeds with full controls | Additional frozen protocol and distinct approval |

**CUDA remains untested in this release.** Modes C and D default to plan inspection. A successful engineering run cannot promote itself to a larger experiment. No final evaluation set is accessible. Save the exported ZIP before disconnecting.
""")
    add(
        """
#@title 1 · Run settings
MODE = "A" #@param ["A","B","C","D"]
CPU_OPT_IN = False #@param {type:"boolean"}
CPU_MODEL = "gpt1" #@param ["gpt1","smol"]
CPU_SNAPSHOT = "" #@param ["","smol","qwen","instruct"]
REPLAY_RADAR_ADAPTER = False #@param {type:"boolean"}
GPU_STAGE = "profile" #@param ["profile","integration"]
GPU_MODEL = "qwen" #@param ["qwen","instruct"]
PRECISION = "bf16" #@param ["bf16","fp16"]
EXECUTE_GPU = False #@param {type:"boolean"}
ARM_LIST = "" #@param {type:"string"}
# Empty selects the registered defaults. Separate alternative arm names with spaces.
# Choices: frozen distill risk tb vargrad hellinger forward entropy grpo rtb
MOUNT_DRIVE = False #@param {type:"boolean"}
PROJECT_DIR = "" #@param {type:"string"}
RUN_NAME = "" #@param {type:"string"}
RESUME = False #@param {type:"boolean"}
EXPORT_ONLY = False #@param {type:"boolean"}
AUTO_DOWNLOAD = False #@param {type:"boolean"}
# These refer to *external* review artifacts. Never paste secrets or grant contents.
APPROVAL_FILE = "" #@param {type:"string"}
FREEZE_COMMIT = "" #@param {type:"string"}
PROTOCOL_FILE = "" #@param {type:"string"}
# Set only for an already provisioned interpreter with the exact pinned dependencies.
PYTHON_OVERRIDE = "" #@param {type:"string"}
""",
        True,
    )
    add("""
### 2 · Verify the embedded source
This cell unpacks only UTF-8 project code, tests, hashes and dependency pins. No model weights, authorization files, or partner implementation are embedded. The code and license are readable in the local source directory. A checksum detects damage. It does not authenticate a notebook obtained from an untrusted location.
""")
    add(
        '''
#@title Verify and unpack the pinned repository files
import base64, hashlib, json, os, re, subprocess, sys, tempfile, time, zipfile, zlib
from pathlib import Path
from IPython.display import FileLink, display, Markdown, Image

PIN = "@SOURCE@"
PARTNER = "@PEER@"
PAYLOAD_SHA = "@SHA@"
PAYLOAD = """
@PAYLOAD@
"""
raw = zlib.decompress(base64.b64decode(PAYLOAD))
if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA:
    raise ValueError("source integrity")
if MODE not in {"A","B","C","D"}:
    raise ValueError("mode")
if MODE in {"A","B"} and EXECUTE_GPU:
    raise ValueError("CPU mode selected")
if MODE=="B" and not CPU_OPT_IN and not EXPORT_ONLY:
    raise PermissionError("Mode B needs explicit CPU_OPT_IN")
if (CPU_SNAPSHOT or REPLAY_RADAR_ADAPTER) and (MODE!="B" or not CPU_OPT_IN):
    raise PermissionError("Run optional model checks in Mode B only")
if REPLAY_RADAR_ADAPTER and CPU_MODEL!="smol":
    raise ValueError("CHECK_08 requires the SmolLM2 checkpoint")
if not (3,12)<=sys.version_info[:2]<=(3,13) or sys.platform!="linux":
    raise RuntimeError("Use a Linux Python 3.12 runtime (tested) or qualify 3.13 first")
if MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
BASE = Path(PROJECT_DIR or ("/content/drive/MyDrive/EPISTEMIC2-LH001" if MOUNT_DRIVE else "LH001")).expanduser().resolve()
if MODE in {"C","D"} and EXECUTE_GPU and not EXPORT_ONLY:
    if not APPROVAL_FILE or not Path(APPROVAL_FILE).is_file() or not RUN_NAME:
        raise PermissionError("Provide the actual approval receipt and bound RUN_NAME")
    if not (PROJECT_DIR or MOUNT_DRIVE):
        raise PermissionError("Select a persistent, single-writer run volume")
if (RESUME or EXPORT_ONLY) and not RUN_NAME:
    raise ValueError("Use the previously printed run name")
if MODE in {"C","D"} and not RUN_NAME:
    raise ValueError("Choose a stable RUN_NAME before reviewing a GPU plan")
if not RUN_NAME:
    RUN_NAME = MODE.lower()+"-"+str(time.time_ns())
if not re.fullmatch(r"[a-zA-Z0-9_-]{1,96}",RUN_NAME):
    raise ValueError("RUN_NAME must be a simple label")
CACHE = BASE/"model-cache"
OUT = BASE/"runs"/RUN_NAME
BASE.mkdir(parents=True,exist_ok=True)
SRC = Path(tempfile.mkdtemp(prefix="lh001-"))
for name,content in json.loads(raw).items():
    path = (SRC/name).resolve()
    if not path.is_relative_to(SRC) or (name!="LICENSE" and path.suffix not in {".py",".json",".txt"}):
        raise ValueError("unexpected file")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content,encoding="utf-8")
print("Ready", PIN, SRC, "\\nKeep this run name", RUN_NAME, "\\nArtifacts",OUT)
''',
        True,
        cellView="form",
    )
    add("""
### 3 · Isolated dependencies
Linux Python 3.12 was tested locally. An existing exact environment can be selected through `PYTHON_OVERRIDE`. The default CPU install uses the public PyTorch CPU wheel index and PyPI. No change is made to Colab's kernel packages. GPU execution requires a provisioned, driver-compatible CUDA build of torch 2.15.0 and the pinned user-space stack. Inspect the matrix on that interpreter before seeking approval. A CPU preview has a different software hash.
""")
    add(
        '''
#@title Check package pins and configure subprocesses
BASE_ENV = os.environ.copy()
for key in ("PYTHONHOME","PYTHONPATH","HF_TOKEN","HUGGING_FACE_HUB_TOKEN"):
    BASE_ENV.pop(key,None)
BASE_ENV.update(PYTHONNOUSERSITE="1",PYTHONPATH=str(SRC),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                HF_HUB_DISABLE_XET="1",MPLBACKEND="Agg",MPLCONFIGDIR=str(SRC/"plot-cache"),
                CUBLAS_WORKSPACE_CONFIG=":4096:8",HF_HUB_DISABLE_TELEMETRY="1",
                PIP_DISABLE_PIP_VERSION_CHECK="1",PYTHONHASHSEED="0")
CPU_ENV = {**BASE_ENV,"CUDA_VISIBLE_DEVICES":""}
REQ = SRC/"experiments/epistemic2/requirements.txt"
if PYTHON_OVERRIDE:
    PY = Path(PYTHON_OVERRIDE).absolute()
else:
    if EXECUTE_GPU and not EXPORT_ONLY:
        raise PermissionError("No automatic GPU installation. Select a reviewed CUDA interpreter.")
    VENV = Path.cwd()/(".lh001-cpu-"+PIN[:10])
    PY = VENV/"bin/python"
    if not PY.is_file():
        try:
            subprocess.run([sys.executable,"-m","venv",str(VENV)],env=CPU_ENV,check=True)
        except subprocess.CalledProcessError:
            subprocess.run([sys.executable,"-m","venv","--without-pip",str(VENV)],env=CPU_ENV,check=True)
    if subprocess.run([str(PY),"-m","pip","--version"],env=CPU_ENV,capture_output=True).returncode==0:
        PIP = [str(PY),"-m","pip"]
    else:
        PIP = [sys.executable,"-m","pip","--python",str(PY)]
    if not (VENV/"installed").is_file():
        subprocess.run(PIP+["install","-q","--no-deps","--index-url","https://download.pytorch.org/whl/cpu","torch==2.15.0+cpu"],check=True,env=CPU_ENV)
        subprocess.run(PIP+["install","-q","-r",str(REQ)],check=True,env=CPU_ENV)
        subprocess.run(PIP+["check"],check=True,env=CPU_ENV)
        (VENV/"installed").write_text(PIN)

def run(args, *, gpu=False, capture=False):
    if gpu and not (EXECUTE_GPU and MODE in {"C","D"} and APPROVAL_FILE and not EXPORT_ONLY):
        raise PermissionError("GPU operation denied")
    proc=subprocess.run([str(PY),*map(str,args)],cwd=SRC,env=BASE_ENV if gpu else CPU_ENV,
                        text=True,capture_output=capture)
    if proc.returncode:
        if capture:
            print(proc.stderr[-1800:])
        proc.check_returncode()
    return proc.stdout if capture else None

run(["-c", """
from importlib.metadata import version
from pathlib import Path
for row in Path('experiments/epistemic2/requirements.txt').read_text().splitlines():
    if not row or row.startswith('#'):
        continue
    package,v=row.split('==')
    if version(package)!=v:
        raise ValueError((package,v,version(package)))
if version('torch').split('+')[0]!='2.15.0':
    raise ValueError('unreviewed torch version')
print('PyTorch',version('torch'),'and pinned dependencies verified')
"""])
''',
        True,
    )
    add("""
### 4 · CPU qualification
Mode A runs the local unit suite including the fake Hub cache, mixed-precision probability tests, authorization denials and interrupted training. Mode B's optional snapshot check downloads and verifies a single public Hub revision on CPU. Preserve the resulting receipt with its cache. `CPU_SNAPSHOT="qwen"` qualifies the GPU candidate before a GPU runtime is requested. Do not attempt to run a training arm on CUDA here.
""")
    add(
        """
#@title Test or preflight on CPU
if MODE=="A" and not EXPORT_ONLY:
    run(["-m","pytest","-q","-o","addopts=","tests/epistemic2"])
if MODE=="B" and CPU_SNAPSHOT and not EXPORT_ONLY:
    run(["-m","experiments.epistemic2.preflight",CPU_SNAPSHOT,CACHE,"--opt-in"])
""",
        True,
    )
    add("""
### 5 · Optional RADAR-010 cross-check
For CPU verification select Mode B, `CPU_OPT_IN=True`, `CPU_MODEL="smol"` and `REPLAY_RADAR_ADAPTER=True`. The optional check verifies 53 hashes, loads the saved Hellinger adapter and compares individual scores to the original record. It uses no training steps. The subsequent four-step LH001 smoke run has different data and a separate purpose. Model access is required for both. A network refusal is a blocker for this path. Do not supply private tokens.
""")
    add(
        """
#@title Read-only partner archive and optional independent posterior scoring
def partner_archive():
    folder = CACHE/("radar-"+PARTNER[:12])
    if not (folder/"results/RADAR-010/SHA256_INVENTORY.txt").is_file():
        folder.mkdir(parents=True,exist_ok=True)
        def git(*args):
            subprocess.run(["git","-C",str(folder),*args],check=True,timeout=300,env={**CPU_ENV,"GIT_TERMINAL_PROMPT":"0"})
        git("init","-q")
        git("fetch","--no-tags","--depth=1","--filter=blob:none",
            "https://github.com/KarimGhandour/ai-safety-autoresearch.git",PARTNER)
        git("restore","--source",PARTNER,"--worktree","--","experiments/radar010_epistemic2",
            "results/RADAR-010","notebooks/EPISTEMIC2_Posterior_Matching_Preflight.ipynb")
    return folder

if REPLAY_RADAR_ADAPTER and not EXPORT_ONLY:
    archive=partner_archive()
    notes=BASE/("peer-"+RUN_NAME)
    run(["-m","experiments.epistemic2.reconcile",archive,notes/"reconciliation.json"])
    run(["-m","experiments.epistemic2.smol_replay","--partner",archive,"--cache",CACHE,
         "--out",notes/"inference.json","--opt-in"])
    print("Separate partner results",notes)
""",
        True,
    )

    add("""
### 6 · Review the exact matrix
Frozen, distillation, direct risk, Hellinger, RLOO entropy, VarGrad and GRPO are the defaults in the two larger matrices. Integration and development include half-length distillation at the sampled methods' score count. The printed ID binds the code, software, contexts, model and schedule. A change requires a fresh review. Mode D first prints an unbound matrix hash for writing a protocol. Repeat with the frozen protocol commit to obtain the executable plan hash.
""")
    add(
        """
#@title Verify the planned training budget, without starting training
CMD = ["-m","experiments.epistemic2.campaign","--mode",MODE,"--out",OUT,"--cache",CACHE]
if MODE=="B":
    CMD += ["--opt-in","--model",CPU_MODEL]
if MODE in {"C","D"}:
    CMD += ["--model",GPU_MODEL,"--dtype",PRECISION]
    if MODE=="C":
        CMD += ["--stage",GPU_STAGE]
    if MODE=="D" and FREEZE_COMMIT:
        CMD += ["--freeze",FREEZE_COMMIT]
if ARM_LIST.strip():
    CMD += ["--arms",*ARM_LIST.split()]
if not EXPORT_ONLY:
    preview=json.loads(run(CMD+["--plan-only"],capture=True))
    plan=preview["plan"]
    jobs=plan["jobs"]
    name=BASE/("preview-"+RUN_NAME+"-"+preview["sha256"][:12]+".json")
    name.write_text(json.dumps(preview,indent=2))
    print("Plan SHA-256",preview["sha256"],"\\nSaved",name)
    print(plan["model"],plan["revision"],plan["stage"],plan["dtype"])
    for k in ("updates","scores","rollouts"):
        print(k,sum(j[k] for j in jobs))
    print("Additional shared training scores for offline controls",plan["pooled_control_training_scores"])
    print("Jobs",len(jobs),"|",", ".join(plan["requested_arms"]))
else:
    plan=json.loads((OUT/"plan.json").read_text())
""",
        True,
    )
    add("""
### 7 · Execute or export
A and opted-in B run on CPU. C and D require `EXECUTE_GPU=True`, a named persistent run, a matching external authorization receipt and an approved CPU preflight. D also checks a separately frozen protocol. The notebook cannot issue a grant. Keep a single worker on a single GPU. After a stop, inspect the last committed step and resource ledger. Use `RESUME=True` with the identical settings and run name only after resolving the stop. Never reset the ledger to gain budget.
""")
    add(
        """
#@title Execute the guarded launch
should_run = MODE in {"A","B"} or EXECUTE_GPU
if EXPORT_ONLY:
    run(CMD+["--export-only"])
elif should_run:
    launch=CMD.copy()
    if RESUME:
        launch+=["--resume"]
    if MODE in {"C","D"}:
        launch+=["--authorization",Path(APPROVAL_FILE).resolve()]
        if MODE=="D":
            if not FREEZE_COMMIT or not PROTOCOL_FILE:
                raise PermissionError("An approved freeze and protocol are required")
            launch+=["--protocol",Path(PROTOCOL_FILE).resolve()]
    run(launch,gpu=MODE in {"C","D"})
else:
    print("Preview only. CUDA has not been requested.")
""",
        True,
    )
    add("""
### 8 · Evidence use and cost
TV and risk MAE are lower when better. **Gain** is TV after reassigning forecasts to different contexts minus TV on the correct contexts. Zero is compatible with a constant predictor. Compare the training mean, both ridge probes, and the parameter panel alongside the adaptation curves. Direct risk has no posterior. RTB uses a different target. The development threshold labels are model probabilities. They are not observed adverse events.
""")
    add(
        '''
#@title Summarize verified outputs
def dashboard(out):
    rows=json.loads((out/"completed.json").read_text())
    control_path=out/"controls.json"
    control=json.loads(control_path.read_text())
    def read_verified(path,expected):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("result integrity "+str(path))
        return json.loads(path.read_text())
    def num(x):
        return "—" if x is None else f"{x:.4f}"
    print("Training-only forecasts, ordinary development TV")
    print("mean",num(control["constant"]["mean"]["dev"]["tv"]),"median LP",num(control["constant"]["median_lp"]["dev"]["tv"]))
    for k in ("numeric","frozen_probe"):
        print(k,"  ".join(f"{key} {num(obs['tv'])}" for key,obs in control[k]["panels"].items()))
    lines=["|Fit|Initial TV|Final TV|Gain|Shift TV|Risk MAE|Scores|Fit s|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        path=out/row["path"]
        result=read_verified(path/"results.json",row["receipt"])
        evidence=read_verified(path/"evidence.json",row["evidence"])
        read_verified(control_path,row["controls"])
        title=row["arm"]+(" (short)" if row["comparison"]=="equal_scores" else "")+" · "+str(row["seed"])
        lines.append("|"+"|".join([title,num(result["curves"][0].get("tv")),num(row["tv"]),num(row["alignment_gain"]),
            num(evidence.get("parameters",{}).get("tv")),num(row["risk"]),str(row["scores"]),num(result["counters"]["train_s"])])+"|")
    display(Markdown("\\n".join(lines)))
    if (out/"resource-ledger.json").exists():
        ledger=json.loads((out/"resource-ledger.json").read_text())
        print("Cumulative GPU wall charge",ledger["charged_s"],"seconds",ledger["attempts"][-1])
    else:
        for path in sorted(out.glob("attempt-*.json")):
            print("CPU receipt",json.loads(path.read_text()))

if (OUT/"completed.json").is_file() and (should_run or EXPORT_ONLY):
    dashboard(OUT)
    graph=BASE/("curves-"+RUN_NAME+".png")
    run(["-c", """
import json,sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
out=Path(sys.argv[1])
groups=defaultdict(list)
for row in json.loads((out/'completed.json').read_text()):
    trial=json.loads((out/row['path']/'results.json').read_text())
    if row['arm']!='rtb' and row['step']:
        groups[row['arm']+(' short' if row['comparison']=='equal_scores' else '')].append(trial['curves'])
if not groups:
    sys.exit(0)
fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
for j,(label,curves) in enumerate(groups.items()):
    for axis,metric in zip(ax,('tv','risk_mae')):
        if metric not in curves[0][0]:
            continue
        values=np.array([[p[metric] for p in curve] for curve in curves])
        axis.plot([p['scores'] for p in curves[0]],values.mean(0),'o-',ms=3,label=label,color='C'+str(j%10))
for axis,name in zip(ax,('Posterior TV','Risk MAE')):
    axis.set_title(name)
    axis.grid(alpha=.18)
    axis.set_xlabel('Training score presentations')
    axis.spines[['top','right']].set_visible(False)
ax[1].legend(fontsize=7,ncol=2)
fig.savefig(sys.argv[2],dpi=155)
""",OUT,graph])
    if graph.exists():
        display(Image(filename=str(graph)))
''',
        True,
    )
    add("""
### 9 · Recover the results
The archive contains the plan, completed results, controls, per-arm evidence, resource receipts, previous and current checkpoint files where available. The full backbone, private authorization and model cache stay outside. The optional partner replay writes separate JSON files. If the launch cell failed, inspect the stop information, then run the export cell. To resume on another compatible runtime, restore the same directory layout including the checkpoints, cache and cumulative ledger. Keep the original authorization outside the run directory.
""")
    add(
        """
#@title Verify ZIP integrity and download on request
def export_bundle():
    if not (OUT/"plan.json").is_file():
        print("No experiment output. A plan preview creates no training checkpoint.")
        return
    run(CMD+["--export-only"])
    target=OUT.with_suffix(".zip")
    with zipfile.ZipFile(target) as f:
        if f.testzip() is not None or OUT.name+"/plan.json" not in f.namelist():
            raise ValueError("damaged export")
    artifacts=[target]
    if (BASE/("curves-"+RUN_NAME+".png")).exists():
        artifacts.append(BASE/("curves-"+RUN_NAME+".png"))
    artifacts.extend(sorted((BASE/("peer-"+RUN_NAME)).glob("*.json")))
    if AUTO_DOWNLOAD:
        from google.colab import files
    for path in artifacts:
        print("SHA-256",hashlib.sha256(path.read_bytes()).hexdigest(),path)
        if AUTO_DOWNLOAD:
            files.download(str(path))
        else:
            display(FileLink(os.path.relpath(path)))
export_bundle()
""",
        True,
    )
    nb.validate(book)
    PATH.write_text(nb.writes(book) + "\n")
    print(PATH, sha)


if __name__ == "__main__":
    build()
