"""Small matched-objective trainer. No network dependency. Development panels only."""

import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy
import torch
from torch.nn import functional as F

from .decoding import CausalDecoder, PrefixDecoder, reference
from .features import FeatureDecoder
from .objectives import ARMS, loss
from .panels import data_id, evaluate, identity
from .storage import Halt, Meter, Streams, put, restore, save, source_hash, tensor_hash
from .worlds import masks, score, verify_splits


@dataclass(frozen=True)
class Fit:
    arm: str
    seed: int = 801301
    lr: float = 0.002
    steps: int = 100
    batch: int = 8
    group: int = 8
    accum: int = 1
    replay: int = 0  # extra past draws per context, counted separately
    capacity: int = 32
    temp: float = 1.0
    eps: float = 0.0
    temper: float = 1.0
    wd: float = 0.0001
    clip: float = 1.0
    eval_every: int = 25
    save_every: int = 25
    eval_batch: int = 8
    eval_chunk: int = 64
    init_scale: float = 128.0
    trace: bool = False

    def __post_init__(self):
        if self.arm not in ARMS or not 0 <= self.seed < 2**32:
            raise ValueError("unknown arm or seed")
        if not all(
            type(x) is int and x > 0
            for x in (
                self.steps,
                self.group,
                self.batch,
                self.accum,
                self.capacity,
                self.eval_every,
                self.save_every,
                self.eval_batch,
                self.eval_chunk,
            )
        ):
            raise ValueError("positive integer schedule required")
        if self.group < 2 or not 0 <= self.replay <= self.capacity:
            raise ValueError("invalid group or replay")
        if not (
            self.lr > 0
            and 0 < self.clip
            and 0 <= self.wd
            and 0 < self.temp
            and 0 <= self.eps <= 1
            and 0 < self.temper <= 1
            and 0 < self.init_scale
        ):
            raise ValueError("hyperparameters outside scope")
        if any(not math.isfinite(v) for v in asdict(self).values() if isinstance(v, float)):
            raise ValueError("numerical parameters must be finite")
        if self.arm in ("entropy", "grpo", "distill", "risk", "frozen") and (
            self.replay or self.eps or self.temp != 1
        ):
            raise ValueError("fresh on-policy or exact arm")
        if self.arm != "forward" and self.temper != 1:
            raise ValueError("tempering")
        if self.arm == "frozen" and self.steps != 1:
            raise ValueError("set frozen run length to 1 (zero updates)")


def runtime(device):
    info = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        device=str(device),
        cpu=platform.machine(),
        threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if device.type == "cuda":
        info.update(
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
            tf32=torch.backends.cuda.matmul.allow_tf32,
        )
    return info


def _trainable(model, arm):
    result = {}
    for n, p in model.named_parameters():
        if p.requires_grad and (
            n.startswith("risk_head.") == (arm == "risk")
            or (arm == "risk" and n.startswith(("body.", "lm.")))
        ):
            result[n] = p
    return result


def _reference_digest(model):
    static = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    static.extend(model.named_buffers())
    if isinstance(model, FeatureDecoder):
        static.append(("frozen.feature.cache", model.features))
    return tensor_hash(static)


class Train:
    """One arm. Caller constructs an identical initialized model per seed, never chains arms."""

    def __init__(self, model, data, fit, provenance, directory, *, guard=None):
        self.cfg = fit
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.guard = guard
        if self.device.type == "cuda":
            from .permit import Session

            if not isinstance(guard, Session) or not guard.approved:
                raise PermissionError("GPU authorization")
        self.meter = Meter(self.device)
        self.check()
        self.directory = Path(directory)
        self.data = data
        self.train = data["train"]
        if not self.train or not data["dev"] or fit.batch > len(self.train):
            raise ValueError("invalid panel size")
        verify_splits({k: [x.case for x in v] for k, v in data.items() if not k.startswith("dev_")})
        train_keys = {x.case.key for x in self.train}
        for key, rows in data.items():
            if key != "train" and train_keys.intersection(o.case.key for o in rows):
                raise ValueError("training group reused in evaluation")
            if any(x.case.radices != tuple(map(len, model.grammar.slots)) for x in rows):
                raise ValueError("semantic grammar mismatch")
            if any(x.case.copy == 100 for x in rows):
                raise ValueError(
                    "sampler requires positive support, handle structural zeros separately"
                )
        self.arm = fit.arm
        if self.arm == "rtb" and not isinstance(model, (CausalDecoder, FeatureDecoder)):
            raise ValueError("need a togglable reference")
        # Save every trainable tensor, including inactive heads. Never unfreeze embeddings.
        self.parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
        self.active = _trainable(model, self.arm)
        self.streams = Streams(fit.seed, self.device)
        self.partition = None
        if self.arm == "tb":
            self.partition = torch.nn.Parameter(torch.zeros(len(self.train), device=self.device))
            self.parameters["partition"] = self.partition
            self.active["partition"] = self.partition
        self.backbone = _reference_digest(model)
        self.meta = dict(
            config=asdict(fit),
            data=data_id(data),
            model=provenance,
            grammar=asdict(model.grammar),
            init=tensor_hash(model.named_parameters()),
            backbone=self.backbone,
            active_params=sum(p.numel() for p in self.active.values())
            if self.arm != "frozen"
            else 0,
            source=source_hash(),
            runtime=runtime(self.device),
            target="reference_times_likelihood" if fit.arm == "rtb" else "simulator_joint",
        )
        self.id = identity(self.meta)
        self.opt = torch.optim.AdamW(
            self.active.values(), lr=fit.lr, weight_decay=fit.wd, foreach=False
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=fit.steps, eta_min=fit.lr * 0.1
        )
        use_scaler = self.device.type == "cuda" and any(
            p.dtype == torch.float16 for p in model.parameters()
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=fit.init_scale)
        self.buffer = [[] for _ in self.train]
        self.seen = [set() for _ in self.train]
        self.step = 0
        self.curves = []
        self.history = []
        self.trace = []
        self.test = {}
        self.counts = dict(
            scores=0,
            fresh=0,
            replay=0,
            teacher_trajectories=0,
            context_visits=0,
            exact_vectors=0,
            scalar_labels=0,
            reference_trajectories=0,
            offline_scores=0,
            fresh_choice_tokens=0,
            train_s=0.0,
            eval_s=0.0,
        )
        self.ref = self.probe()
        self.receipt = {}

    def check(self):
        if self.guard is not None:
            self.guard.check()

    def probe(self):
        if not isinstance(self.model, (CausalDecoder, FeatureDecoder)):
            return None
        with reference(self.model):
            h = torch.arange(self.model.grammar.size, device=self.device)[None, :]
            return self.model.score([self.data["dev"][0].observation], h)[0].detach().cpu()

    def verify(self):
        if self.backbone != _reference_digest(self.model):
            raise RuntimeError("frozen parameters changed")
        if self.ref is not None:
            tol = 0 if self.device.type == "cpu" else 2e-4
            torch.testing.assert_close(self.probe(), self.ref, rtol=0, atol=tol)

    def snapshot(self):
        # torch.save serializes eagerly. No references are retained after the write.
        return dict(
            id=self.id,
            step=self.step,
            params={k: v.detach() for k, v in self.parameters.items()},
            opt=self.opt.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            rng=self.streams.get(),
            history=self.history,
            trace=self.trace,
            curves=self.curves,
            buffer=self.buffer,
            seen=[sorted(a) for a in self.seen],
            counts=self.counts,
            test=self.test,
            ref=self.ref,
            resources=self.meter.current(),
            config=self.meta,
        )

    def checkpoint(self, status):
        self.receipt = save(self.directory, self.snapshot(), status)
        put(self.directory / "usage.json", self.meter.current())

    def load(self):
        obj = restore(self.directory, self.id)
        if set(obj["params"]) != set(self.parameters) or identity(obj["config"]) != self.id:
            raise ValueError("state layout")
        with torch.no_grad():
            for k, v in self.parameters.items():
                v.copy_(obj["params"][k])
        self.opt.load_state_dict(obj["opt"])
        self.scheduler.load_state_dict(obj["scheduler"])
        self.scaler.load_state_dict(obj["scaler"])
        self.streams.set(obj["rng"])
        for k in ("step", "curves", "history", "buffer", "trace", "test", "counts", "ref"):
            setattr(self, k, obj[k])
        self.seen = [set(a) for a in obj["seen"]]
        usage = self.directory / "usage.json"
        previous = json.loads(usage.read_text()) if usage.exists() else {}
        self.meter.prior = {k: max(v, previous.get(k, 0)) for k, v in obj["resources"].items()}
        self.receipt = json.loads((self.directory / "active.json").read_text())
        self.verify()

    def queries(self, idx, h):
        """Charge every requested target. Even distillation pays for repeated normalization."""
        draws = h.detach().cpu().numpy()
        rows = []
        for i, values in zip(idx, draws, strict=True):
            self.seen[i].update(map(int, values))
            rows.append(np.stack(score(self.train[i].case, values)))
        self.counts["scores"] += h.numel()
        return torch.as_tensor(np.stack(rows), device=self.device, dtype=torch.float64).unbind(1)

    def batch(self, idx):
        cfg = self.cfg
        device = self.device
        rows = [self.train[i] for i in idx]
        ctx = [r.observation for r in rows]
        self.counts["context_visits"] += len(idx)
        if self.arm in ("distill", "risk"):
            h = torch.arange(self.model.grammar.size, device=device).expand(len(idx), -1)
            joint = sum(self.queries(idx, h))
            self.counts["exact_vectors"] += len(idx)
            if self.arm == "risk":
                mask = masks(rows[0].case, np.arange(h.size(1)))[1]
                labels = joint.softmax(-1)[:, torch.as_tensor(mask, device=device)].sum(1)
                self.counts["scalar_labels"] += len(idx)
                return F.binary_cross_entropy_with_logits(
                    self.model.risk(ctx).double(), labels
                ), 0.0
            self.counts["teacher_trajectories"] += h.numel()
            return loss(self.arm, self.model.score(ctx, h)[0], joint=joint).mean(), 0.0
        # Replay from previously completed visits only. Fresh samples are never replaced.
        n = min(cfg.replay, min(len(self.buffer[i]) for i in idx))
        sampled, rescored = [], []
        trace = isinstance(self.model, PrefixDecoder)
        h, lq, lb = self.model.sample(
            ctx,
            cfg.group,
            self.streams.sampling,
            cfg.temp,
            cfg.eps,
            **({"trace": sampled} if trace else {}),
        )
        self.check()
        prior, ll = self.queries(idx, h)
        costs = self.counts
        costs["fresh"] += h.numel()
        costs["fresh_choice_tokens"] += h.numel() * len(self.model.grammar.slots)
        if cfg.replay or cfg.trace:
            block = torch.stack([h.double(), prior, ll, lb.double()], -1).cpu().tolist()
            previous = []
            for i, draws in zip(idx, block, strict=True):
                old = self.streams.memory.sample(self.buffer[i], n)
                previous.append(old)
                items = [(int(x), p, y, z, self.step + 1) for x, p, y, z in draws]
                if cfg.trace:
                    self.trace.append(dict(context=i, items=items, old=old))
                if cfg.replay:
                    self.buffer[i] = (self.buffer[i] + items)[-cfg.capacity :]
            if n:
                past = torch.tensor(previous, dtype=torch.double, device=device)
                h = torch.cat([h, past[:, :, 0].long()], -1)
                prior = torch.cat([prior, past[:, :, 1]], -1)
                ll = torch.cat([ll, past[:, :, 2]], -1)
                costs["replay"] += len(idx) * n
        self.check()
        target, behavior = self.model.score(
            ctx, h, cfg.temp, cfg.eps, **({"trace": rescored} if trace else {})
        )
        gap = float(
            torch.stack(
                [
                    (lq - target[:, : cfg.group].detach()).abs().max(),
                    (lb - behavior[:, : cfg.group].detach()).abs().max(),
                ]
            ).max()
        )
        precision = {p.dtype for p in self.model.parameters()}
        threshold = (
            0.06 if torch.bfloat16 in precision else (0.01 if torch.float16 in precision else 5e-5)
        )
        if trace:
            from .parity import differences

            fresh = [(a[:, : cfg.group], b[:, : cfg.group]) for a, b in rescored]
            details = differences(
                self.model.grammar,
                h[:, : cfg.group],
                sampled,
                fresh,
                (lq, lb),
                (target[:, : cfg.group], behavior[:, : cfg.group]),
            )
            slot_gap = max(max(details[k]["max_all_by_slot"]) for k in ("target", "behavior"))
            if self.step == 0 or not math.isfinite(gap) or max(gap, slot_gap) > threshold:
                put(
                    self.directory
                    / f"parity-batch-{self.step}-{self.counts['context_visits']}.json",
                    dict(contexts=idx, **details),
                )
            if not math.isfinite(slot_gap) or slot_gap > threshold:
                raise FloatingPointError(f"rollout token mismatch {slot_gap}")
        if not math.isfinite(gap) or gap > threshold:
            raise FloatingPointError(f"rollout conditional mismatch {gap}")
        costs["teacher_trajectories"] += h.numel()
        if self.arm == "rtb":
            with reference(self.model):
                base = self.model.score(ctx, h)[0]
            costs["reference_trajectories"] += h.numel()
            value = loss(self.arm, target, reference=base, likelihood=ll)
        else:
            value = loss(
                self.arm,
                target,
                joint=prior + ll,
                temper=cfg.temper,
                log_z=None if self.partition is None else self.partition[idx],
            )
        return value.mean(), gap

    def advance(self):
        t = time.monotonic()
        self.opt.zero_grad(set_to_none=True)
        cfg = self.cfg
        visits = []
        total, gap = 0.0, 0.0
        for _ in range(cfg.accum):
            self.check()
            idx = self.streams.context.choice(len(self.train), cfg.batch, replace=False).tolist()
            visits.append(idx)
            value, mismatch = self.batch(idx)
            gap = max(gap, mismatch)
            if not torch.isfinite(value):
                raise FloatingPointError("nonfinite loss")
            total += float(value.detach()) / cfg.accum
            self.scaler.scale(value / cfg.accum).backward()
        self.scaler.unscale_(self.opt)
        for name, p in self.active.items():
            if p.grad is None:
                raise RuntimeError("detached parameter " + name)
        norm = torch.nn.utils.clip_grad_norm_(list(self.active.values()), cfg.clip, foreach=False)
        if not torch.isfinite(norm):
            raise FloatingPointError("nonfinite gradient")
        self.check()
        lr = self.opt.param_groups[0]["lr"]
        self.scaler.step(self.opt)
        self.scaler.update()
        if not torch.stack([p.detach().isfinite().all() for p in self.active.values()]).all():
            raise FloatingPointError("nonfinite parameter")
        self.scheduler.step()
        self.step += 1
        self.history.append(
            dict(
                step=self.step,
                loss=total,
                lr=lr,
                grad=float(norm),
                visits=visits,
                rollout_max_abs=gap,
                scores=self.counts["scores"],
            )
        )
        self.meter.synchronize()
        self.counts["train_s"] += time.monotonic() - t

    def evaluation(self, final):
        t = time.monotonic()
        output = {}
        for name, rows in self.data.items():
            if not final and name != "dev":
                continue
            self.check()
            result = evaluate(
                self.model,
                rows,
                self.arm,
                self.cfg.eval_batch,
                self.cfg.eval_chunk,
                raw=final,
                check=self.check,
            )
            self.counts["offline_scores"] += result["offline_scores"]
            output[name] = result
        self.meter.synchronize()
        self.counts["eval_s"] += time.monotonic() - t
        self.curves.append(
            dict(
                step=self.step,
                train_s=self.counts["train_s"],
                scores=self.counts["scores"],
                unique=sum(map(len, self.seen)),
                **{k: v for k, v in output["dev"].items() if k != "rows"},
            )
        )
        if final:
            self.test = output

    def report(self, status):
        return dict(
            run_id=self.id,
            status=status,
            metadata=self.meta,
            step=self.step,
            resources=self.meter.current(),
            counters=dict(**self.counts, unique=sum(map(len, self.seen))),
            history=self.history,
            curves=self.curves,
            evaluation=self.test,
            trained_sha256=tensor_hash(self.parameters.items()),
            checkpoint=self.receipt,
        )

    def run(self, *, resume=False, pause_at=None):
        if pause_at is not None and not 0 < pause_at < self.cfg.steps:
            raise ValueError("bad stop")
        exists = (self.directory / "active.json").exists()
        if exists != resume:
            raise FileExistsError("choose a new directory or explicitly resume a valid run")
        if exists:
            self.load()
            if self.test:
                return self.report("complete")
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.checkpoint("ready")
        try:
            if not self.curves:
                self.evaluation(final=self.arm == "frozen")
                self.checkpoint("initial" if not self.test else "complete")
            while self.step < self.cfg.steps and self.arm != "frozen":
                self.check()
                self.advance()
                done = self.step == self.cfg.steps
                if self.step % self.cfg.eval_every == 0 or done:
                    self.evaluation(final=done)
                if pause_at == self.step:
                    self.verify()
                    self.checkpoint("paused")
                    return self.report("paused")
                if not done and (
                    self.step % self.cfg.save_every == 0 or self.step % self.cfg.eval_every == 0
                ):
                    self.checkpoint("running")
            self.verify()
            self.checkpoint("complete")
            result = self.report("complete")
            put(self.directory / "results.json", result)
            return result
        except (Exception, KeyboardInterrupt) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                why = "oom"
            elif isinstance(exc, Halt):
                why = "guard"
            elif isinstance(exc, FloatingPointError):
                why = "nonfinite"
            elif isinstance(exc, KeyboardInterrupt):
                why = "interrupt"
            else:
                why = "exception"
            # Never serialize a torn update. The preceding checkpoint stays the recovery point.
            usage = self.meter.current()
            previous = json.loads((self.directory / "active.json").read_text())
            put(self.directory / "usage.json", usage)
            fault = dict(
                run_id=self.id,
                reason=why,
                error_type=type(exc).__name__,
                attempt_step=self.step,
                counters=self.counts,
                resources=usage,
                last_valid=previous,
            )
            put(self.directory / f"stop-{time.time_ns()}.json", fault)
            raise
