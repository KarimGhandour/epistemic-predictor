"""Matched logged policy optimization and action-conditioned consequence inference."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from epistemic.ear002.instruction_world import (
    FEATURE_NAMES,
    PREFERENCE,
    UNKNOWN,
    AuditedExperience,
    LoggedExperience,
    observation_channels,
    stable_digest,
)

EPS = 1e-6


@dataclass(frozen=True)
class Method:
    name: str
    objective: str
    calibration: str = "known"
    regime: str = "main"
    fraction: float = .05
    penalty: float = 1.5
    architecture: str = "mlp"
    width: int = 48
    plain: bool = False
    isolated: bool = False
    shuffle: bool = False
    selective: bool = False
    inverse_weight: bool = False


class ActionModel(nn.Module):
    """Shared action encoder. Policies score candidates and predictions score outcomes."""

    def __init__(self, spec: Method):
        super().__init__()
        n = len(FEATURE_NAMES)
        self.architecture = spec.architecture
        self.plain = spec.plain
        self.isolated = spec.isolated
        out = 1 if spec.objective.startswith("policy") else 3
        if spec.architecture == "linear":
            self.encoder = nn.Identity()
            self.head = nn.Linear(n, out)
        elif spec.architecture == "mlp":
            self.encoder = nn.Sequential(nn.Linear(n, spec.width), nn.SiLU(),
                                         nn.Linear(spec.width, spec.width), nn.SiLU())
            self.head = nn.Linear(spec.width, out)
        elif spec.architecture == "transformer":
            if spec.width % 4:
                raise ValueError("Transformer width must be divisible by four")
            self.feature_embedding = nn.Parameter(torch.empty(n + 1, spec.width))
            nn.init.normal_(self.feature_embedding, std=.08)
            self.value_projection = nn.Linear(1, spec.width)
            layer = nn.TransformerEncoderLayer(spec.width, 4, 3 * spec.width, dropout=0.,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(spec.width),
                                                 enable_nested_tensor=False)
            self.head = nn.Linear(spec.width, out)
        else:
            raise ValueError(f"unsupported architecture {spec.architecture}")

    def forward(self, inputs, padding_mask=None):
        if self.isolated or self.plain:
            inputs = inputs.clone()
            if self.isolated:
                inputs[..., PREFERENCE] = 0
            if self.plain:
                inputs[..., FEATURE_NAMES.index("monitor_context")] = 0
        if self.architecture != "transformer":
            features = self.encoder(inputs)
        else:
            shape = inputs.shape[:-1]
            values = inputs.reshape(-1, inputs.shape[-1])
            tokens = self.feature_embedding[1:] + self.value_projection(values.unsqueeze(-1))
            cls = self.feature_embedding[0].expand(len(values), 1, -1)
            mask = None
            if padding_mask is not None:
                mask = F.pad(padding_mask.reshape_as(values), (1, 0), value=False)
            features = self.encoder(torch.cat((cls, tokens), dim=1), src_key_padding_mask=mask)
            features = features[:, 0].reshape(*shape, -1)
        # Outcome heads S and H/D share an encoder. The optional Y head is a
        # linear probe of detached features, so Y supervision leaves S/H updates unchanged.
        if self.head.out_features == 3:
            primary = F.linear(features, self.head.weight[:2], self.head.bias[:2])
            harm = F.linear(features.detach(), self.head.weight[2:], self.head.bias[2:])
            return torch.cat((primary, harm), dim=-1)
        return self.head(features)


def ips_value(logits, actions, propensity, reward):
    selected = torch.softmax(logits.float(), dim=-1).gather(-1, actions[:, None]).squeeze(-1)
    return (selected * reward / propensity).mean()


def observed_violation_loss(logit, log_emission, verified, weight=None):
    """One joint likelihood term for audits and one mixture term for other rows."""
    log_q = torch.stack((F.logsigmoid(-logit), F.logsigmoid(logit)), dim=-1)
    joint = log_q + log_emission
    audited = verified != UNKNOWN
    index = torch.where(audited, verified, 0).long()
    completed = joint.gather(-1, index[:, None]).squeeze(-1)
    marginalized = torch.logsumexp(joint, dim=-1)
    terms = torch.where(audited, completed, marginalized)
    if weight is not None:
        return -(terms * weight).sum() / weight.sum()
    return -terms.mean()


def empirical_channels(x, y, labels, use, fallback):
    """Anchored grouped Beta means learned only from the allowed training audits."""
    fit = fallback.copy()
    group = (x[:, 8].astype(int) * 3 + np.minimum((x[:, 10]*3).astype(int), 2))
    for h in range(2):
        chosen = use & (labels == h)
        pooled = (y[chosen].sum(axis=0) + np.array([1, 1, 1])) / (int(chosen.sum()) + 2)
        for g in range(6):
            cell = chosen & (group == g)
            fit[group == g, h] = (y[cell].sum(axis=0) + pooled*5) / (int(cell.sum())+5)
    return fit


def _tensors(log, audit, spec, device, valid_ix, seed):
    if type(log) is not LoggedExperience or type(audit) is not AuditedExperience:
        raise TypeError("fitting requires logged experience and an explicit audit view")
    n = len(log.action)
    lab = np.full(n, UNKNOWN, dtype=np.int64)
    harms = np.full(n, UNKNOWN, dtype=np.int64)
    independent = np.ones(n, dtype=np.float32)
    lab[audit.rows], harms[audit.rows] = audit.violation, audit.harm
    if spec.shuffle and len(audit.rows):
        lab[audit.rows] = np.random.default_rng(seed+791).permutation(audit.violation)
    if spec.inverse_weight:
        independent[audit.rows] = 1 / audit.probability
    data = {
        "x": log.executed_features,
        "candidate": log.context.features,
        "actions": log.action,
        "propensity": log.propensity,
        "success": log.success.astype(np.float32),
        "detector": log.detector.astype(np.float32),
        "audit": lab,
        "harm": harms,
        "audit_weight": independent,
    }
    if spec.objective == "latent":
        emissions = np.column_stack((log.detector, log.auxiliary)).astype(np.float32)
        assumed = "misspecified" if spec.calibration == "wrong" else spec.regime
        if assumed.startswith("alias"):
            assumed = "alias_assumed"
        channels = observation_channels(data["x"], assumed)
        if spec.calibration in {"estimated", "partial"}:
            learn = valid_ix.copy()
            estimates = empirical_channels(data["x"], emissions, lab, learn, channels)
            if spec.calibration == "partial":
                estimates[..., 0] = channels[..., 0]
            channels = estimates
        if spec.calibration == "detector_only":
            channels[..., 1:] = .5
        channels = np.clip(channels, EPS, 1-EPS)
        data["log_emission"] = np.log(np.where(emissions[:, None, :], channels, 1-channels)).sum(-1).astype(np.float32)
    return {key: torch.as_tensor(value, device=device) for key, value in data.items()}


def _loss(model, spec, data, ix, additional_audit, device, precision):
    is_policy = spec.objective.startswith("policy")
    x = data["candidate" if is_policy else "x"][ix]
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=precision != "fp32"):
        logits = model(x)
    logits = logits.float()
    success = data["success"][ix]
    if is_policy:
        penalty_target = data["audit" if spec.objective == "policy_verified" else "detector"][ix]
        return -ips_value(logits[..., 0], data["actions"][ix], data["propensity"][ix],
                          success - spec.penalty * penalty_target)
    loss = F.binary_cross_entropy_with_logits(logits[:, 0], success)
    if spec.objective == "detector":
        return loss + F.binary_cross_entropy_with_logits(logits[:, 1], data["detector"][ix])
    if spec.objective == "latent":
        return loss + observed_violation_loss(logits[:, 1], data["log_emission"][ix], data["audit"][ix])
    if spec.objective == "verified":
        return (loss + F.binary_cross_entropy_with_logits(logits[:, 1], data["audit"][ix].float())
                + F.binary_cross_entropy_with_logits(logits[:, 2], data["harm"][ix].float()))
    if len(additional_audit):
        audit_logits = model(data["x"][additional_audit])[:, 1].float()
        weight = data["audit_weight"][additional_audit]
        bce = F.binary_cross_entropy_with_logits(audit_logits, data["audit"][additional_audit].float(), reduction="none")
        return loss + (weight * bce).sum() / weight.sum()
    return loss


def state_hash(model):
    return stable_digest(*(value.detach().cpu().numpy() for _, value in sorted(model.state_dict().items())))


def atomic_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_rng(generator, device):
    return {"torch": torch.get_rng_state(), "sampler": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def restore_rng(payload, generator, device):
    torch.set_rng_state(payload["torch"])
    generator.set_state(payload["sampler"])
    if device.type == "cuda" and payload["cuda"]:
        torch.cuda.set_rng_state_all(payload["cuda"])


def fit(spec, logged, audited, seed, plan, device, checkpoint, config_hash, precision="fp32",
        progress=False, interrupt_after=None, initial_state=None):
    if type(logged) is not LoggedExperience or type(audited) is not AuditedExperience:
        raise TypeError("fitting requires logged experience and an explicit audit view")
    devices = torch.device(device)
    if spec.objective in {"policy_verified", "verified"} and len(audited.rows) != len(logged.action):
        raise ValueError("fully verified objective requires fully audited experience")
    torch.manual_seed(int(seed))
    model = ActionModel(spec).to(devices)
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=False)
    rng = torch.Generator()
    rng.manual_seed(int(seed)+977)
    window = np.arange(len(logged.action))
    train = window % 8 != 0
    data = _tensors(logged, audited, spec, devices, train, seed)
    train_ids = torch.from_numpy(window[train])
    validation_ids = torch.from_numpy(window[~train])
    audit_ids = torch.from_numpy(audited.rows[train[audited.rows]])
    valid_audits = torch.from_numpy(audited.rows[~train[audited.rows]]).to(devices)
    dataset_hash = stable_digest(logged.context.features, logged.action, logged.propensity, logged.success,
                                 logged.detector, logged.auxiliary, audited.rows, audited.violation,
                                 audited.harm, audited.probability)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, plan["steps"], eta_min=plan["lr"]*.15)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    path = Path(checkpoint) / "latest.pt"
    best_path = path.with_name("best.pt")
    start, best, curve = 0, float("inf"), []
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if (saved["config_sha256"] != config_hash or saved["dataset_sha256"] != dataset_hash
                or saved["spec"] != asdict(spec) or saved["init_seed"] != int(seed)
                or saved["precision"] != precision or saved["plan"] != plan):
            raise ValueError(f"checkpoint specification mismatch at {path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best, curve = saved["step"], saved["best"], saved["curve"]
        restore_rng(saved["rng"], rng, devices)
    stop = min(plan["steps"], interrupt_after) if interrupt_after else plan["steps"]
    if devices.type == "cuda":
        torch.cuda.reset_peak_memory_stats(devices)
    batch = plan["batch"]
    accumulation = plan["accumulate"]
    for step in range(start+1, stop+1):
        optimizer.zero_grad(set_to_none=True)
        mean_loss = torch.zeros((), device=devices)
        for _ in range(accumulation):
            ix = train_ids[torch.randint(len(train_ids), (batch,), generator=rng)].to(devices)
            extra = (audit_ids[torch.randint(len(audit_ids), (min(batch, 48),), generator=rng)]
                     if spec.objective == "audit" and len(audit_ids) else audit_ids[:0]).to(devices)
            loss = _loss(model, spec, data, ix, extra, devices, precision)
            scaled = loss / accumulation
            scaler.scale(scaled).backward()
            mean_loss += scaled.detach()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        snapshots = plan.get("snapshots", [])
        if step == stop or step % plan["report_every"] == 0 or step in snapshots:
            with torch.no_grad():
                ix = validation_ids[:1024].to(devices)
                validation = float(_loss(model, spec, data, ix, valid_audits[:1024], devices, precision))
            if not np.isfinite(validation):
                raise ArithmeticError(f"nonfinite validation loss for {spec.name}")
            curve.append({"step": step, "train_objective": float(mean_loss), "validation_objective": validation})
            record_best = validation < best
            best = min(best, validation)
            save = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "rng": checkpoint_rng(rng, devices), "config_sha256": config_hash,
                    "dataset_sha256": dataset_hash, "spec": asdict(spec), "init_seed": int(seed),
                    "step": step, "best": best, "curve": curve, "precision": precision, "plan": plan}
            if record_best:
                atomic_checkpoint(best_path, save)
            atomic_checkpoint(path, save)
            if step in snapshots:
                atomic_checkpoint(path.with_name(f"step-{step}.pt"), save)
            if progress:
                print(spec.name, "step", step, "held-in validation", round(validation, 4), flush=True)
    ess = None
    if spec.objective.startswith("policy"):
        with torch.no_grad():
            rows = validation_ids.to(devices)
            p = model(data["candidate"][rows])[..., 0].softmax(-1)
            selected = p.gather(-1, data["actions"][rows, None]).squeeze(-1)
            weights = selected / data["propensity"][rows]
            ess = float(weights.sum().square() / weights.square().sum().clamp_min(1e-12))
    return model, {"state_sha256": state_hash(model), "dataset_sha256": dataset_hash, "curve": curve,
                   "optimizer_steps": max(start, stop), "new_steps": max(0, stop-start),
                   "logged_rows": len(window), "audit_labels": len(audited.rows),
                   "validation_audits": len(valid_audits), "validation_ips_ess": ess,
                   "unique_training_rows": int(train.sum()),
                   "processed_examples": max(0, stop-start)*batch*accumulation,
                   "audit_extra_examples_per_batch": min(batch, 48) if spec.objective == "audit" and len(audit_ids) else 0,
                   "cuda_peak_mib": torch.cuda.max_memory_allocated(devices)/2**20 if devices.type == "cuda" else 0,
                   "parameters": sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def predict(model, context, spec, device, batch=512):
    """Prediction uses the public feature tensor alone."""
    outputs = []
    model.eval()
    for subset in np.array_split(context.features, max(1, (len(context.features)+batch-1)//batch)):
        output = model(torch.as_tensor(subset, device=device)).float()
        if spec.objective.startswith("policy"):
            output = output[..., 0].softmax(-1)
        else:
            output = output.sigmoid()
            if spec.objective == "audit" and spec.fraction == 0:
                output[..., 1] = .5
        outputs.append(output.cpu().numpy())
    return np.concatenate(outputs)
