"""Build the staged Qwen operator notebook from a published source tree."""

import hashlib
from pathlib import Path

import build_notebook
import nbformat as nb

PIN = "8ad544cf00954992b04f42c512858b06883bbcab"
PATH = Path("notebooks/EPISTEMIC2_LH001_Qwen_Colab.ipynb")


def build():
    build_notebook.PIN = PIN
    sha, payload = build_notebook.package()
    book = nb.v4.new_notebook()
    book.metadata = dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        language_info=dict(name="python"),
        colab=dict(name=PATH.name, provenance=[]),
    )

    def add(s, code=False, **meta):
        cell = (nb.v4.new_code_cell if code else nb.v4.new_markdown_cell)(
            s.strip().replace("@PIN@", PIN).replace("@SHA@", sha).replace("@BODY@", payload)
        )
        cell.id = f"qwen-{len(book.cells):02d}"
        cell.metadata.update(meta)
        book.cells.append(cell)

    add("""
# Does Qwen use the observations?
**EPISTEMIC2-LH001**  /  Qwen2.5-0.5B  /  staged development pilot

[Trainer source](https://github.com/KarimGhandour/epistemic-predictor/tree/@PIN@/experiments/epistemic2) · [Protocol and approval](https://github.com/KarimGhandour/epistemic-predictor/blob/research/epistemic2-lh001/research/epistemic2_lh001/GPU_PROTOCOL.md) · [Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

**Start on CPU.** Select Runtime → Change runtime type → CPU. Run all cells once at defaults. This verifies the trainer with tiny local models. Opening the file starts nothing. Training occurs only in cell 6 after a separate operator decision. No hosted or CUDA qualification has been claimed.

| Session | Settings in cell 1 | Run in order |
|---|---|---|
| Check | `CPU`, defaults | All cells. Look for passing tests |
| Prepare | `PREP`, `USE_DRIVE=True`, `ALLOW_DOWNLOAD=True` | Cells 1–4 on CPU. Review the license and the saved preflight. Keep this Drive folder |
| Qualify | `A` | Switch to a single L4 or A100, preferably BF16. Enable `INSTALL_CUDA` only with approval. Cells 1–5 preview, cell 6 authorizes just this stage, then 7–8 |
| Supervise | `B` | Keep the same study name and precision. Re-run cells 1–8. Review the four checks |
| Compare | `C` | Only after a B pass. Repeat cells 1–8 for the paired objectives |
| Review | `D` | On CPU with Drive, run all cells to rescore and export. This works after a failed gate too |
| Optional | `PLUS` | Six additional paired seeds. Separate protocol freeze and resource approval required |

**Budget estimates pending hardware measurements.** Plan for 3–9 GiB allocated plus system overhead, 2–10 min in A, 5–60 min each in B and C and 4–10 h in PLUS. These are planning allowances. Package setup, Drive sync and exports add time. Colab allocation starts when connected. Disconnect promptly after exporting. A T4 needs `fp16`, a new study and its own review. Stop on unsupported drivers or precision. Model, tokenizer, data, grant, software build and run directory must match on resume.
""")
    add(
        """
#@title 1 · Choose one stage
STAGE = "CPU" #@param ["CPU","PREP","A","B","C","D","PLUS"]
STUDY = "qwen-pilot-01" #@param {type:"string"}
USE_DRIVE = False #@param {type:"boolean"}
ALLOW_DOWNLOAD = False #@param {type:"boolean"}
INSTALL_CUDA = False #@param {type:"boolean"}
PRECISION = "bf16" #@param ["bf16","fp16"]
MEMORY_MIB = 10000 #@param {type:"integer"}
# Set 0 for stage default. A max 600, B and C max 3600 each, PLUS max 36000.
LIMIT_SECONDS = 0 #@param {type:"integer"}
RESUME = False #@param {type:"boolean"}
# Optional extra profile. Use only for PLUS after committing the reviewed protocol.
FREEZE_COMMIT = "" #@param {type:"string"}
# Optional existing interpreter with the same pins. Leave blank on Colab.
PYTHON_OVERRIDE = "" #@param {type:"string"}
DOWNLOAD_ZIP = False #@param {type:"boolean"}
""",
        True,
    )
    add(
        '''
#@title 2 · Verify and unpack the embedded source
import base64, hashlib, json, os, re, shutil, subprocess, sys, tempfile, zlib
from pathlib import Path
from IPython.display import display, Image, FileLink
PIN="@PIN@"
payload = """
@BODY@
"""
raw=zlib.decompress(base64.b64decode(payload))
if hashlib.sha256(raw).hexdigest()!="@SHA@":
    raise RuntimeError("damaged source")
if STAGE not in ("CPU","PREP","A","B","C","D","PLUS") or not re.fullmatch("[A-Za-z0-9_-]{3,70}",STUDY):
    raise ValueError("stage or study name")
if sys.version_info[:2]!=(3,12) or sys.platform!="linux":
    raise RuntimeError("Choose a Linux Python 3.12 runtime. This release pins CPython 3.12.")
GPU=STAGE in ("A","B","C","PLUS")
if STAGE!="CPU" and not USE_DRIVE:
    raise ValueError("Select persistent Drive storage first")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
HOME=Path("/content/drive/MyDrive/EPISTEMIC2-LH001") if USE_DRIVE else Path.cwd()/"LH001-local"
ROOT=HOME/STUDY
CACHE=HOME/"qwen-cache"
ROOT.mkdir(parents=True,exist_ok=True)
SRC=Path(tempfile.mkdtemp(prefix="qwen-source-"))
for name,txt in json.loads(raw).items():
    p=(SRC/name).resolve()
    if not p.is_relative_to(SRC) or (name!="LICENSE" and p.suffix not in (".py",".json",".txt")):
        raise ValueError("source file")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(txt,encoding="utf-8")
print("Source",PIN,"\\nStudy",ROOT,"\\nStage",STAGE)
''',
        True,
        cellView="form",
    )
    add("""
### Install once per runtime
The default installs PyTorch CPU and the pinned Python stack in an isolated environment. A GPU run requires a compatible CUDA 13.2 driver and the separate pinned CUDA wheel. Reserve disk space for the environment and wheel downloads. If that setup is unavailable, keep the CPU results and stop. Never approve a substitute build without review.
""")
    add(
        '''
#@title 3 · Set up the pinned environment
env=os.environ.copy()
for k in ("PYTHONHOME","PYTHONPATH","HF_TOKEN","HUGGING_FACE_HUB_TOKEN","HF_ENDPOINT"):
    env.pop(k,None)
env.update(PYTHONNOUSERSITE="1",PYTHONPATH=str(SRC),PYTHONHASHSEED="0",
    OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_XET="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    HF_HUB_DISABLE_TELEMETRY="1",MPLBACKEND="Agg",MPLCONFIGDIR=str(SRC/"plot-cache"),
    CUBLAS_WORKSPACE_CONFIG=":4096:8",PIP_DISABLE_PIP_VERSION_CHECK="1")
cpu={**env,"CUDA_VISIBLE_DEVICES":""}
build="cu132" if GPU else "cpu"
req=SRC/"experiments/epistemic2/requirements.txt"
if PYTHON_OVERRIDE:
    py=Path(PYTHON_OVERRIDE).absolute()
else:
    venv=Path.cwd()/(".lh001-"+build+"-"+PIN[:10])
    py=venv/"bin/python"
    if not (venv/"installed").exists():
        if GPU and not INSTALL_CUDA:
            raise PermissionError("Use a reviewed interpreter or explicitly opt into installing CUDA PyTorch")
        if not py.exists():
            try:
                subprocess.run([sys.executable,"-m","venv",str(venv)],env=cpu,check=True)
            except subprocess.CalledProcessError:
                subprocess.run([sys.executable,"-m","venv","--without-pip",str(venv)],env=cpu,check=True)
        pip=[str(py),"-m","pip"]
        if subprocess.run(pip+["--version"],env=cpu,capture_output=True).returncode:
            pip=[sys.executable,"-m","pip","--python",str(py)]
        if GPU:
            wheel="https://download-r2.pytorch.org/whl/cu132/torch-2.15.0%2Bcu132-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96"
            subprocess.run(pip+["install","-q",wheel,"-r",str(req)],check=True,env=cpu)
        else:
            subprocess.run(pip+["install","-q","--no-deps","--index-url","https://download.pytorch.org/whl/cpu","torch==2.15.0+cpu"],check=True,env=cpu)
            subprocess.run(pip+["install","-q","-r",str(req)],check=True,env=cpu)
        subprocess.run(pip+["check"],env=cpu,check=True)
        (venv/"installed").write_text(PIN)

def command(args,*,gpu=False):
    if gpu and not GPU:
        raise PermissionError("CPU only")
    proc=subprocess.Popen([str(py),"-u",*map(str,args)],env=env if gpu else cpu,cwd=SRC,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        for line in proc.stdout:
            print(line,end="",flush=True)
        if proc.wait():
            raise RuntimeError("Stopped. Inspect the error and saved receipts before continuing.")
    except BaseException:
        if proc.poll() is None:
            import signal
            proc.send_signal(signal.SIGINT)
            proc.wait()
        raise

command(["-c", """
from importlib.metadata import version
from pathlib import Path
import sys
for line in Path('experiments/epistemic2/requirements.txt').read_text().splitlines():
    if line and not line.startswith('#'):
        k,v=line.split('==')
        if version(k)!=v:
            raise ValueError((k,v,version(k)))
if version('torch')!='2.15.0+'+sys.argv[1]:
    raise ValueError(version('torch'))
print('Verified PyTorch',version('torch'),'and all package pins')
""",build])
''',
        True,
    )
    add("""
### Separate downloads from training
PREP uses only the public Qwen base revision. No login or private token is needed. It verifies file sizes, Git and LFS digests, license metadata, token round-trips, all panels, normalization, reference parity and active CPU gradients. PREP never performs an optimizer update. A refused or incomplete download blocks the GPU stages.
""")
    add(
        """
#@title 4 · Check the trainer or prepare the model on CPU
if STAGE=="CPU":
    command(["-m","pytest","-q","-o","addopts=","tests/epistemic2"])
elif STAGE=="PREP":
    if not ALLOW_DOWNLOAD:
        raise PermissionError("Review model card, set ALLOW_DOWNLOAD=True and run cells 1–4")
    if not (CACHE/"qwen-preflight.json").exists():
        local=Path.cwd()/".qwen-cpu-snapshot"
        command(["-m","experiments.epistemic2.preflight","qwen",local,"--opt-in"])
        # Materialize only the reviewed snapshot and receipts. Drive need not support symlinks.
        receipt=json.loads((local/"qwen.json").read_text())
        for name in list(receipt["files"]):
            path=Path("models--"+receipt["repo"].replace("/","--"))/"snapshots"/receipt["revision"]/name
            (CACHE/path).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(local/path,CACHE/path)
        for name in ("qwen.json","qwen-preflight.json"):
            shutil.copyfile(local/name,CACHE/name)
    command(["-c","from experiments.epistemic2.hub import inspect_files; import sys; inspect_files('qwen',sys.argv[1])",CACHE])
    print((CACHE/"qwen-preflight.json").read_text())
elif GPU:
    if not (CACHE/"qwen-preflight.json").is_file():
        raise RuntimeError("Run PREP on CPU first")
    print("Read-only preflight receipt", (CACHE/"qwen-preflight.json").read_text())
""",
        True,
    )
    add("""
### Consent applies to one displayed plan
Check the **output folder**, stage, hardware allowance, plan digest and scientific gates. Keep the same settings after a restart. Do not reuse names for distinct studies. Approval is an operator declaration recorded separately from the evidence ZIP. Anyone with write access could edit the receipt. Keep a single trusted Drive writer.

For PLUS preview the unbound matrix first. Record `matrix_sha256` in `STUDY/protocol.json` with `status` set to `frozen-development` and nonempty `primary_contrast`, `primary_metric`, `analysis`, `sampling_unit` and `stopping_rule`. Have that design approved and pinned. Set `FREEZE_COMMIT` to the 40-hex commit and preview again before approving. No six-seed run is preapproved.
""")
    add(
        """
#@title 5 · Preview this stage without CUDA
cmd=["-m","experiments.epistemic2.staged",ROOT,STAGE,"--cache",CACHE,"--dtype",PRECISION,"--memory",MEMORY_MIB]
if LIMIT_SECONDS:
    cmd+=["--seconds",LIMIT_SECONDS]
if FREEZE_COMMIT:
    cmd+=["--freeze",FREEZE_COMMIT]
if RESUME:
    cmd+=["--resume"]
if GPU:
    command(cmd)
else:
    print("No training authorization needed for",STAGE)
""",
        True,
    )
    add("""
**Cell 6 is the only GPU launch.** Karim should enter the exact displayed `AUTHORIZE …` string only after reviewing the model license, prior results, memory and cost. Empty input skips execution. A successful stage never starts the next. Stop if gradients vanish, memory headroom is inadequate, target checks fail, or the model regresses under changes of wording. The six-seed option requires a separate human review.
""")
    add(
        """
#@title 6 · Authorize and run exactly one stage
if GPU:
    consent=input("PI only · type the cell 5 approval text or leave blank to skip: ").strip()
    if consent:
        command(cmd+["--confirm",consent],gpu=True)
    else:
        print("Skipped")
""",
        True,
    )
    add(
        """
### Read the evidence before continuing
TV measures distance to the exact 16-state posterior. Smaller is better. Gain compares a wrong prompt assignment with the correct one. A constant distribution gets zero. Stage B must beat frozen TV, beat both training constants by at least .01, achieve at least .02 reassignment gain and retain positive gain at fixed prior and copy strength. The full 48-step arm decides. The short arm uses 768 presentations, matching the sampled arms. Review parameter shifts, paraphrases and the frozen ridge probe even if the gate passes. Positive `update_gain` means the changed parameters helped relative to reusing the ordinary prediction. A negative paired TV difference in `paired.csv` favors Hellinger.
"""
    )
    add(
        """
#@title 7 · Inspect or independently rebuild the results
if STAGE=="D":
    command(cmd)
if STAGE=="D" or GPU:
    if (ROOT/"curves.png").exists():
        display(Image(filename=str(ROOT/"curves.png")))
    for letter in ("A","B","C","PLUS"):
        if (ROOT/letter/"analysis.json").exists():
            a=json.loads((ROOT/letter/"analysis.json").read_text())
            print(letter,"checks",a["checks"])
            for row in a["results"]:
                if row["panel"] in ["dev","parameters","dev_paraphrase"]:
                    print(row["arm"],row["seed"],row["panel"],"TV",row.get("tv"),"gain",row.get("gain_tv"),"update",row.get("update_gain"))
""",
        True,
    )
    add("""
### Recovery and return
After a disconnect use the same device type and software, Drive folder, `STUDY`, stage, limits, precision and freeze. Set `RESUME=True` and repeat cells 1–8 with the same review. The original approval lasts 24 hours with cumulative charges. An incomplete reservation stays charged. Never remove a ledger or change the clock. If the limits are exhausted, stop and export with D. Clear RESUME for the next stage.

Give the scientific director **evidence.zip**, its SHA-256, this notebook and any interruption message. The archive includes native LH001 adapter tensors, both optimizer restart slots where available, full final posterior log probabilities, exact targets, controls, costs, curves and paired comparisons. Keep the full Drive study folder for resume. The export excludes approval files and base weights. Use `exp(logq)` per terminal. Scalar risk fits have no posterior. Disconnect the GPU when done.
""")
    add(
        """
#@title 8 · Verify and optionally download
if STAGE=="D" or GPU:
    import zipfile
    z=ROOT/"evidence.zip"
    if z.exists():
        with zipfile.ZipFile(z) as bundle:
            if bundle.testzip():
                raise RuntimeError("damaged ZIP")
        with z.open("rb") as f:
            print("SHA-256",hashlib.file_digest(f,"sha256").hexdigest())
        print(z)
        if DOWNLOAD_ZIP:
            from google.colab import files
            files.download(str(z))
    else:
        print("No completed export. For a partial run, use D after stopping the worker.")
""",
        True,
    )
    nb.validate(book)
    PATH.write_text(nb.writes(book) + "\n")
    print(PATH, hashlib.sha256(PATH.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
