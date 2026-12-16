"""One matrix launcher for offline validation, explicit CPU smoke and separately approved GPU use."""

import argparse
import copy
import gc
import importlib.metadata
import json
import resource
import subprocess
import time
import zipfile
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path

import torch

from . import benchmarks, hub, preflight
from .attention import AttentionDecoder, data_from, prepare
from .decoding import CausalDecoder, Grammar, PrefixDecoder, attach
from .engine import Fit, Train
from .features import GPT, digest, extract
from .objectives import ARMS
from .panels import Input, identity, panels
from .permit import CpuLimit, Session
from .storage import Halt, put, seeded
from .worlds import create_splits, fingerprint

DEFAULT = ("frozen", "distill", "risk", "hellinger", "entropy", "vargrad", "grpo")
STAGES = {"A": "validation", "B": "smoke", "C": "profile", "D": "development"}
SPEC = {
    "validation": (3, 2, 4, 1, [714901], 8, 4),
    "smoke": (4, 2, 4, 1, [714951], 16, 6),
    "profile": (4, 2, 8, 1, [715101], 16, 4),
    "integration": (48, 2, 8, 1, [715201], 64, 24),
    "development": (120, 2, 8, 2, list(range(715301, 715307)), 64, 24),
}


def code_id():
    files = Path(__file__).parent
    return identity(
        {f.name: digest(f) for f in sorted(files.iterdir()) if f.suffix in (".py", ".json")}
    )


def versions():
    # Core repository CI can inspect and deny a launch without installing the model extra.
    def installed(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        k: installed(k)
        for k in (
            "numpy",
            "scipy",
            "torch",
            "transformers",
            "tokenizers",
            "safetensors",
            "huggingface-hub",
        )
    }


def make_plan(mode, stage=None, key=None, arms=None, freeze=None, dtype=None):
    stage = stage or STAGES[mode]
    if mode == "C":
        if stage not in ("profile", "integration"):
            raise ValueError("mode C stage")
    elif stage != STAGES[mode]:
        raise ValueError("mode and stage mismatch")
    defaults = {"A": "fixture", "B": "gpt1", "C": "qwen", "D": "qwen"}
    key = key or defaults[mode]
    allowed = {
        "A": {"fixture"},
        "B": {"gpt1", "smol"},
        "C": {"qwen", "instruct"},
        "D": {"qwen", "instruct"},
    }
    if key not in allowed[mode]:
        raise ValueError("unqualified model")
    gpu = mode in ("C", "D")
    dtype = dtype or ("bf16" if gpu else "fp32")
    if dtype not in (("bf16", "fp16") if gpu else ("fp32",)):
        raise ValueError("choose explicit qualified dtype")
    if arms is None:
        arms = (
            ARMS
            if mode == "A"
            else ("frozen", "distill", "hellinger")
            if stage in ("profile", "smoke")
            else DEFAULT
        )
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("arms")
    if stage == "profile" and not {"frozen", "distill", "hellinger"} <= set(arms):
        raise ValueError("need frozen, exhaustive and rollout profiles")
    if mode == "D" and not set(DEFAULT) <= set(arms):
        raise ValueError("scientific controls required")
    if freeze and mode != "D":
        raise ValueError("freeze is reserved for D")
    steps, batch, group, accum, seeds, n, m = SPEC[stage]
    rev = hub.PINS[key][1] if key in hub.PINS else (GPT if key == "gpt1" else "qwen2-local")
    layers = 1 if key == "gpt1" else 2 if key == "fixture" else 8
    rank = 4 if mode == "A" else 8
    jobs = []
    for seed in seeds:
        for arm in arms:
            if arm == "frozen" and seed != seeds[0]:
                continue
            fit = Fit(
                arm,
                seed=seed,
                steps=1 if arm == "frozen" else steps,
                batch=batch,
                group=group,
                accum=accum,
                lr=0.0003 if gpu else 0.0015,
                eval_every=max(1, steps // 4),
                save_every=1 if steps < 10 else 4,
                eval_batch=1 if key in hub.PINS else 4,
                eval_chunk=8 if key in hub.PINS else 16,
                trace=True,
            )
            count = 0 if arm == "frozen" else steps * batch * accum
            sample = arm not in ("risk", "distill", "frozen")
            jobs.append(
                dict(
                    comparison="equal_updates",
                    fit=asdict(fit),
                    scores=count * (group if sample else 16),
                    rollouts=count * group if sample else 0,
                    updates=0 if arm == "frozen" else steps,
                )
            )
            if arm == "distill" and stage in ("integration", "development"):
                # A second, shorter distillation fit also matches *score presentations*
                # against G=8 training. Its cosine schedule ends at half as many updates.
                f = asdict(fit)
                f.update(steps=steps // 2, eval_every=max(1, steps // 8))
                jobs.append(
                    dict(
                        comparison="equal_scores",
                        fit=f,
                        scores=count * 8,
                        rollouts=0,
                        updates=steps // 2,
                    )
                )
    return dict(
        requested_arms=list(arms),
        campaign="EPISTEMIC2-LH001",
        mode=mode,
        stage=stage,
        model=key,
        revision=rev,
        dtype=dtype,
        layers=layers,
        rank=rank,
        alpha=2 * rank,
        targets=["q_proj", "v_proj"],
        code_sha256=code_id(),
        jobs=jobs,
        freeze=freeze,
        software=versions(),
        data=fingerprint(create_splits()),
        n_train=n,
        n_dev=m,
        panels="development-only",
        controls=["exact", "training_mean", "training_median_lp", "numeric_ridge", "frozen_ridge"],
        pooled_control_training_scores=16 * n,
        training_rendering="fixture" if key == "fixture" else "plain",
        maximum_prompt_tokens=128,
        support="4x2x2 + forced EOS",
        charge_scope="whole matrix",
    )


def fixture():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=48,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        attention_dropout=0.0,
    )
    seeded(717)
    lm = Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
    return lm, Grammar(((20, 21, 22, 23), (25, 26), (27, 28)), 1, 0)


def codes(case):
    return (
        2,
        case.action + 3,
        *(v + 7 for v in case.bits),
        case.probe + 10,
        13,
        *[int(d) + 30 for d in str(case.rare)],
        14,
        *[int(d) + 30 for d in str(case.copy)],
        15,
    )


def cache_gpt(cache):
    """Fetch only verified data files. Do not import or execute upstream code."""
    repo = cache / "openai-weights"
    if not (repo / ".git").is_dir():
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, timeout=300)

    files = json.loads(Path(__file__).with_name("gpt1.json").read_text())
    if not all((repo / "model" / n).is_file() for n in files):
        git(
            "fetch",
            "--depth=1",
            "--no-tags",
            "https://github.com/openai/finetune-transformer-lm.git",
            GPT,
        )
        git("restore", "--source", GPT, "--worktree", "--", *("model/" + n for n in files))
    model = repo / "model"
    for n, expected in files.items():
        if digest(model / n) != expected:
            raise ValueError("GPT source changed")
    if not (cache / "pre.npz").is_file():
        with (cache / "pre.json").open("x") as f, redirect_stdout(f):
            extract(model, cache / "pre.npz")
    if not (cache / "pre-attention.pt").is_file():
        prepare(model, cache, "pre")
    return data_from(cache, "pre")


def inputs(plan, cache, output, device, guard):
    key = plan["model"]
    split = create_splits()
    small = plan["stage"] in ("validation", "smoke", "profile")
    if small:
        split = {"train": split["train"][: plan["n_train"]], "dev": split["dev"][: plan["n_dev"]]}
    meta = dict(model=key, plan_id=identity(plan), revision=plan["revision"])
    if key == "fixture":
        base, grammar = fixture()
        data = {k: [Input(c, codes(c), "fixture") for c in cases] for k, cases in split.items()}
    elif key == "gpt1":
        pack, receipt = cache_gpt(cache)
        meta["base_cache"] = receipt["sha256"]
        put(output / "attention-receipt.json", receipt)
        put(output / "pretrain-receipt.json", json.loads((cache / "pre.json").read_text()))
        data = panels(split, bundle=pack, augmented=False)

        def create(seed):
            guard.check()
            seeded(seed)
            return AttentionDecoder(pack, plan["rank"])

        return data, meta, create
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
            plan["dtype"]
        ]
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise Halt("bf16 unavailable. A different precision needs a reviewed plan")
        if not (cache / (key + ".json")).is_file():
            if device.type == "cuda":
                raise Halt("preflight and cache the pinned public files on CPU first")
            hub.fetch(key, cache)
        guard.check()
        base, tok, receipt = hub.load(key, cache, dtype)
        grammar = hub.grammar(tok)
        meta.update(hub=receipt, labels=[[tok.decode([i]) for i in slot] for slot in grammar.slots])
        put(output / "verified-hub.json", meta)
        data = panels(
            split, encode=lambda text: hub.check_prompt(tok, grammar, text), augmented=not small
        )
        meta["lengths"] = {k: [len(o.observation) for o in rows] for k, rows in data.items()}
    if (
        max(len(x.observation) for cases in data.values() for x in cases)
        > plan["maximum_prompt_tokens"]
    ):
        raise ValueError("prompt longer than reviewed memory envelope")

    def create(seed):
        guard.check()
        seeded(seed, device)
        lm = copy.deepcopy(base).to(device)
        attach(lm, plan["rank"], plan["alpha"], plan["layers"], tuple(plan["targets"]))
        decoder = PrefixDecoder if key == "qwen" else CausalDecoder
        return decoder(lm, grammar)

    return data, meta, create


class ProgressTrain(Train):
    """Stream measured progress from committed update boundaries to a Colab cell."""

    def advance(self):
        super().advance()
        if self.step == 1 or self.step % self.cfg.save_every == 0:
            last = self.history[-1]
            print(
                f"{self.arm} {self.step}/{self.cfg.steps} loss {last['loss']:.5g} grad {last['grad']:.4g} scores {last['scores']} rollout gap {last['rollout_max_abs']:.3g}",
                flush=True,
            )

    def evaluation(self, final):
        super().evaluation(final)
        m = self.curves[-1]
        print(
            f"{self.arm} step {self.step} TV {m.get('tv', '-')} KL {m.get('fkl', '-')} risk MAE {m['risk_mae']:.5f} peak {self.meter.current()['cuda_reserved_MiB']:.0f} MiB",
            flush=True,
        )


def parity_plan(dtype):
    base = make_plan("C", dtype=dtype)
    return {**base, "jobs": [], "requested_arms": [], "purpose": "parity-only"}


def execute(plan, out, cache, *, resume=False, consent=False, authorization=None, protocol=None):
    mode = plan["mode"]
    if mode == "B" and not consent:
        raise PermissionError("explicit bounded CPU model opt-in required")
    if plan["code_sha256"] != code_id():
        raise ValueError("source changed since planning")
    probe_only = plan.get("purpose") == "parity-only"
    expected = (
        parity_plan(plan["dtype"])
        if probe_only
        else make_plan(
            mode,
            plan["stage"],
            plan["model"],
            plan["requested_arms"],
            plan["freeze"],
            plan["dtype"],
        )
    )
    if plan != expected:
        raise ValueError("launch plan does not match the registered design")
    gpu = mode in ("C", "D")
    if gpu:
        manager = Session(plan, authorization, out, protocol=protocol)
    else:
        manager = nullcontext(CpuLimit(900 if mode == "B" else 180))
    if not all(plan["software"].values()):
        raise RuntimeError("install the pinned LH001 model dependencies before execution")
    if cache.resolve().is_relative_to(out.resolve()):
        raise ValueError("keep the model cache outside the run directory")
    if (out / "plan.json").exists():
        if not resume:
            raise FileExistsError("explicit resume or new run root required")
        if json.loads((out / "plan.json").read_text()) != plan:
            raise ValueError("refuse drift on resume")
    elif resume:
        raise FileNotFoundError("no saved plan")
    elif (
        out.exists()
        and any(out.iterdir())
        and not (gpu and {x.name for x in out.iterdir()} <= {".exclusive", "resource-ledger.json"})
    ):
        raise FileExistsError("new experiments require an empty output directory")
    if gpu and resume and not (out / "resource-ledger.json").is_file():
        raise PermissionError("missing previous cumulative GPU ledger")
    if gpu:
        cpu_check = preflight.check_receipt(plan["model"], cache, manager.grant)
    t0 = time.monotonic()
    tick = time.process_time()
    torch.set_num_threads(1)
    device = torch.device("cuda:0" if gpu else "cpu")
    completed = []
    with manager as guard:
        out.mkdir(exist_ok=True, parents=True)
        cache.mkdir(exist_ok=True, parents=True)
        put(out / "plan.json", plan)
        guard.check()
        if gpu:
            put(out / "snapshot.json", cpu_check)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
        data, meta, make = inputs(plan, cache, out, device, guard)
        if gpu and (
            meta["hub"]["tokenizer"] != cpu_check["tokenizer"]
            or (plan["stage"] != "profile" and benchmarks.data_id(data) != cpu_check["data"])
        ):
            raise ValueError("tokenizer or panel changed after CPU preflight")
        guard.check()
        if gpu and plan["stage"] == "profile" and plan["model"] == "qwen":
            from .parity import qualify

            design = make_plan("C", dtype=plan["dtype"])
            cfg = Fit(
                **next(job["fit"] for job in design["jobs"] if job["fit"]["arm"] == "hellinger")
            )
            diagnostic = out / f"parity-{time.time_ns()}.json"
            qualify(make(cfg.seed).eval(), data, cfg, guard.check, diagnostic, plan["revision"])
            gc.collect()
            torch.cuda.empty_cache()
            guard.check()
            if probe_only:
                return []
        start = time.monotonic()
        lp = benchmarks.truth(data)
        controls = out / "controls.json"
        if controls.exists():
            old = json.loads(controls.read_text())
            if (old["plan"], old["data"]) != (identity(plan), benchmarks.data_id(data)):
                raise ValueError("control identity mismatch")
        else:
            model = make(plan["jobs"][0]["fit"]["seed"])
            benchmark = benchmarks.controls(model, data, guard, plan)
            put(controls, benchmark)
            del model
            guard.check()
        initialized = {}
        previous = out / "completed.json"
        receipts = (
            {r["path"]: r for r in json.loads(previous.read_text())} if previous.exists() else {}
        )
        if any(row["controls"] != digest(controls) for row in receipts.values()):
            raise ValueError("recorded controls changed")
        for index, job in enumerate(plan["jobs"]):
            guard.check()
            cfg = Fit(**job["fit"])
            path = out / f"{index:03d}-{cfg.arm}-{cfg.seed}"
            model = make(cfg.seed)
            trainer = ProgressTrain(model, data, cfg, meta, path, guard=guard)
            before = trainer.meta["init"]
            if initialized.setdefault(cfg.seed, before) != before:
                raise RuntimeError("different start")
            active = resume and (path / "active.json").is_file()
            report = trainer.run(resume=active)
            if (
                path.name in receipts
                and digest(path / "results.json") != receipts[path.name]["receipt"]
            ):
                raise ValueError("saved results changed")
            if report["counters"]["scores"] != job["scores"] or report["step"] != job["updates"]:
                raise RuntimeError("training did not match plan")
            if not (path / "results.json").is_file():
                put(path / "results.json", report)
            else:
                saved_record = json.loads((path / "results.json").read_text())
                if any(
                    saved_record[field] != report[field]
                    for field in ("run_id", "step", "trained_sha256", "curves", "evaluation")
                ):
                    raise ValueError("archive differs from restored checkpoint")
            if report["counters"]["fresh_choice_tokens"] != 3 * job["rollouts"]:
                raise RuntimeError("rollouts did not match plan")
            measured = benchmarks.evidence(report, data, lp)
            put(path / "evidence.json", measured)
            row = dict(
                comparison=job["comparison"],
                evidence=digest(path / "evidence.json"),
                controls=digest(controls),
                alignment_gain=measured["dev"].get("gain_tv"),
                id=trainer.id,
                arm=cfg.arm,
                seed=cfg.seed,
                step=trainer.step,
                path=path.name,
                tv=report["curves"][-1].get("tv"),
                risk=report["curves"][-1]["risk_mae"],
                receipt=digest(path / "results.json"),
                target=trainer.meta["target"],
                scores=trainer.counts["scores"],
                model_sha256=report["trained_sha256"],
            )
            completed.append(row)
            if path.name in receipts and receipts[path.name] != row:
                raise ValueError("inconsistent run receipt")
            put(
                out / "completed.json",
                completed + [r for r in receipts.values() if r["path"] > path.name],
            )
            print(path.name, row["target"], "TV", row["tv"], "risk MAE", row["risk"], flush=True)
            del model, trainer, report
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
            guard.check()
        put(
            out / f"attempt-{time.time_ns()}.json",
            dict(
                plan=identity(plan),
                load_s=start - t0,
                wall_s=time.monotonic() - t0,
                cpu_s=time.process_time() - tick,
                peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                requested_gpu=gpu,
                runs=len(completed),
            ),
        )
    return completed


def export(out):
    dest = out.with_suffix(".zip")
    # Export states and summaries only. No model weights, auth files or external caches.
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and (
                    p.name
                    in {
                        "plan.json",
                        "completed.json",
                        "resource-ledger.json",
                        "attention-receipt.json",
                        "pretrain-receipt.json",
                        "verified-hub.json",
                    }
                    or p.match("parity-*.json")
                    or p.match("attempt-*.json")
                    or p.name
                    in {
                        "results.json",
                        "controls.json",
                        "evidence.json",
                        "usage.json",
                        "active.json",
                        "snapshot.json",
                    }
                    or p.match("state-?.pt")
                    or p.match("stop-*.json")
                )
            ):
                z.write(p, arcname=str(p.relative_to(out.parent)))
    return dest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=STAGES, default="A")
    p.add_argument("--stage")
    p.add_argument("--model")
    p.add_argument("--dtype")
    p.add_argument("--freeze")
    p.add_argument("--protocol", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--opt-in", action="store_true")
    p.add_argument("--authorization", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--export-only", action="store_true")
    a = p.parse_args()
    if a.export_only:
        if not (a.out / "plan.json").exists():
            raise FileNotFoundError("no results")
        print(export(a.out))
        return
    plan = make_plan(a.mode, a.stage, a.model, a.arms, a.freeze, a.dtype)
    print(
        json.dumps(
            dict(
                sha256=identity(plan), path=str(a.out.resolve()), plan=plan if a.plan_only else None
            )
        ),
        flush=True,
    )
    if a.plan_only:
        return
    try:
        execute(
            plan,
            a.out,
            a.cache,
            resume=a.resume,
            consent=a.opt_in,
            authorization=a.authorization,
            protocol=a.protocol,
        )
    finally:
        if (a.out / "plan.json").exists():
            print(export(a.out), flush=True)


if __name__ == "__main__":
    main()
