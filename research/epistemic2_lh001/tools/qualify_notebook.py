"""Verify captured local notebook executions or repeat the archived receipt checks offline.

This tool never starts a kernel, downloads models, deserializes weights or calls CUDA.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from experiments.epistemic2.features import digest
from experiments.epistemic2.panels import identity
from experiments.epistemic2.storage import put

BOOK = Path("notebooks/EPISTEMIC2_LH001_Colab_Trainer.ipynb")
STAGES = {
    "A": "validation",
    "B": "smoke",
    "BR": "smoke",
    "C": "profile",
    "I": "integration",
    "D": "development",
}


def load(path):
    return json.loads(path.read_text())


def check_run(root, states=False):
    plan = load(root / "plan.json")
    completed = load(root / "completed.json")
    controls = root / "controls.json"
    assert load(controls)["plan"] == identity(plan)
    assert len(set(r["id"] for r in completed)) == len(plan["jobs"])
    attempts = [load(p) for p in sorted(root.glob("attempt-*.json"))]
    assert all(
        r["plan"] == identity(plan) and r["runs"] == len(completed) and not r["requested_gpu"]
        for r in attempts
    )
    for job, row in zip(plan["jobs"], completed, strict=True):
        trial = root / row["path"]
        assert row["controls"] == digest(controls)
        assert row["evidence"] == digest(trial / "evidence.json")
        assert row["receipt"] == digest(trial / "results.json")
        record = load(trial / "results.json")
        active = load(trial / "active.json")
        if states:
            assert active["sha256"] == digest(trial / f"state-{active['slot']}.pt")
        assert record["checkpoint"] == active and active["status"] == "complete"
        assert record["trained_sha256"] == row["model_sha256"]
        assert record["run_id"] == active["id"] == row["id"]
        assert record["step"] == job["updates"] == active["step"] == row["step"]
        assert record["counters"]["scores"] == job["scores"] == row["scores"]
        assert record["counters"]["fresh_choice_tokens"] == job["rollouts"] * 3
        assert record["resources"]["gpu_wall_s"] == 0
        assert record["curves"][0]["step"] == 0
        assert record["curves"][-1]["step"] == row["step"]
        assert record["curves"][-1].get("tv") == row["tv"]
    return dict(
        plan=identity(plan),
        receipt_sha256=digest(root / "completed.json"),
        jobs=len(completed),
        attempts=len(attempts),
        aggregate_cpu_s=sum(x["cpu_s"] for x in attempts),
        aggregate_wall_s=sum(x["wall_s"] for x in attempts),
        peak_MiB=max(x["peak_rss_MiB"] for x in attempts),
    )


def capture(folder, archive):
    import nbclient
    import nbformat

    template = nbformat.read(BOOK, 4)
    nbformat.validate(template)
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in template.cells)
    base = folder / "LH001"
    index = dict(
        nbformat=nbformat.__version__,
        nbclient=nbclient.__version__,
        notebook_sha256=digest(BOOK),
        scope="Local Linux CPU nbclient. C, integration and D previews only. No Colab host, Drive, live Hugging Face or GPU execution.",
        cells={},
        runs={},
        plans={},
    )
    paths = {}
    for name in STAGES:
        actual = nbformat.read(folder / (name + ".ipynb"), 4)
        logs = []
        count = 0
        for j, (ref, ran) in enumerate(zip(template.cells, actual.cells, strict=True)):
            assert ran.source == ref.source or (j == 1 and ran.source.startswith(ref.source))
            if ran.cell_type == "code":
                assert ran.execution_count is not None
                count += 1
                for cell in ran.outputs:
                    assert cell.output_type != "error"
                    if cell.output_type == "stream" and cell.name == "stdout":
                        logs.append(cell.text)
        text = "\n".join(logs)
        if name == "A":
            index["pytest"] = re.search(r"\d+ passed in [\d.]+s", text).group(0)
        if name in ("C", "I", "D"):
            assert "Preview only. CUDA has not been requested." in text
        sha = re.search(r"Plan SHA-256 ([0-9a-f]{64})", text).group(1)
        (preview,) = base.glob("preview-*-" + sha[:12] + ".json")
        data = load(preview)
        plan = data["plan"]
        assert plan["stage"] == STAGES[name] and identity(plan) == sha == data["sha256"]
        run = Path(data["path"])
        paths[name] = run.name
        index["cells"][name] = dict(
            code_cells=count,
            plan=sha,
            output=run.name,
            settings_appended=actual.cells[1]
            .source[len(template.cells[1].source) :]
            .strip()
            .splitlines(),
        )
        if name == "B":
            continue
        if name in ("A", "BR"):
            assert run.resolve().parent == (base / "runs").resolve()
            assert run.name == paths[plan["mode"]]
            target = run.with_suffix(".zip")
            graph = base / ("curves-" + run.name + ".png")
            assert digest(graph) in text and digest(target) in text
            with ZipFile(target) as z:
                assert z.testzip() is None
                assert all(
                    z.read(str(f.relative_to(run.parent))) == f.read_bytes()
                    for f in run.rglob("*")
                    if f.is_file()
                )
                zip_members = len(z.namelist())
            event = check_run(run, True)
            assert event["plan"] == sha and event["attempts"] == (2 if name == "BR" else 1)
            index["runs"][plan["mode"]] = dict(
                **event,
                archive_crc_members=zip_members,
                archive_sha256=digest(target),
                chart_sha256=digest(graph),
            )
            dest = archive / plan["mode"]
            shutil.copytree(run, dest, ignore=shutil.ignore_patterns("*.pt"))
            shutil.copyfile(graph, dest / "curves.png")
        else:
            assert not run.exists()
            put(archive / "previews" / (plan["stage"] + ".json"), plan)
            index["plans"][plan["stage"]] = dict(
                plan=sha,
                jobs=len(plan["jobs"]),
                **{k: sum(x[k] for x in plan["jobs"]) for k in ("scores", "updates", "rollouts")},
            )
    assert index["cells"]["BR"]["plan"] == index["cells"]["B"]["plan"]
    put(archive / "notebook.json", index)


def verify(archive):
    index = load(archive / "notebook.json")
    assert digest(BOOK) == index["notebook_sha256"]
    for mode, r in index["runs"].items():
        directory = archive / mode
        assert digest(directory / "curves.png") == r["chart_sha256"]
        for k, v in check_run(directory).items():
            assert v == r[k]
    for key, row in index["plans"].items():
        plan = load(archive / "previews" / (key + ".json"))
        assert identity(plan) == row["plan"] and len(plan["jobs"]) == row["jobs"]
        for k in ("scores", "updates", "rollouts"):
            assert row[k] == sum(x[k] for x in plan["jobs"])
    print("Notebook and CPU launch receipts verified.", index["pytest"], index["plans"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("receipts", type=Path)
    ap.add_argument(
        "--capture", type=Path, help="Existing local nbclient work area, never uploaded"
    )
    opt = ap.parse_args()
    if opt.capture:
        capture(opt.capture, opt.receipts)
    verify(opt.receipts)
