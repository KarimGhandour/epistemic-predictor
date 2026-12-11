"""Matched neural learners for raw syntax and explicit formal structure."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from epistemic.ear002.ea006_learning import (
    atomic_checkpoint,
    checkpoint_rng,
    restore_rng,
    state_hash,
)
from epistemic.ear002.ea006d_composition import (
    SLOTS,
    STATES,
    VOCAB,
    GrammarContext,
    GrammarLog,
    public_semantics,
)
from epistemic.ear002.instruction_world import stable_digest


class GrammarModel(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind == "G0":
            self.flat = nn.Sequential(nn.Linear(SLOTS*VOCAB + 19, width), nn.SiLU(),
                                      nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        elif kind == "G1":
            self.flat = nn.Sequential(nn.Linear(35, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        elif kind == "G2":
            self.primitive = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
            self.link = nn.Sequential(nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
            self.register_buffer("states", torch.from_numpy(STATES))
        elif kind in {"G3", "G4"}:
            self.token = nn.Embedding(VOCAB, width, padding_idx=0)
            self.atom = nn.Linear(4, width)
            self.action = nn.Linear(3, width)
            self.position = nn.Embedding(SLOTS+5, width)
            if kind == "G3":
                self.recurrent = nn.TransformerEncoderLayer(width, 4, 2*width, dropout=0., batch_first=True, activation="gelu")
            else:
                self.recurrent = nn.GRU(width, width, batch_first=True)
            self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        else:
            raise ValueError(f"unrecognized grammar architecture {kind}")

    def forward(self, syntax, atoms, action, table):
        # Keep the padding token out of the raw one-hot signal itself.
        if self.kind == "G0":
            raw = F.one_hot(syntax, num_classes=VOCAB).to(atoms.dtype)
            raw = raw*(syntax != 0)[..., None]
            return self.flat(torch.cat((raw.flatten(1), atoms.flatten(1), action), -1))
        if self.kind == "G1":
            return self.flat(torch.cat((table, atoms.flatten(1), action), -1))
        if self.kind == "G2":
            cues = self.primitive(atoms[..., :3]).squeeze(-1).float().sigmoid()
            mismatch = torch.where(atoms[..., 3] > .5, 1-cues, cues)
            mass = torch.where(self.states, mismatch[:, None, :], 1-mismatch[:, None, :]).prod(-1)
            fulfillment = (mass*table).sum(-1)
            link = self.link(torch.cat((atoms.flatten(1), action[:, :2]), -1)).float()
            low = link[:, 1].sigmoid()
            risk = low + (1-low)*link[:, 2].sigmoid()*fulfillment
            return torch.stack((link[:, 0], torch.logit(risk.clamp(1e-6, 1-1e-6))), -1)
        leading = torch.cat((self.action(action)[:, None], self.atom(atoms)), 1)
        sequence = torch.cat((leading, self.token(syntax)), 1)
        sequence = sequence + self.position(torch.arange(sequence.shape[1], device=sequence.device))
        if self.kind == "G3":
            mask = torch.cat((torch.zeros_like(leading[..., 0], dtype=torch.bool), syntax == 0), 1)
            hidden = self.recurrent(sequence, src_key_padding_mask=mask)[:, 0]
        else:
            response, _ = self.recurrent(sequence)
            index = 4 + (syntax != 0).sum(1)
            hidden = response[torch.arange(len(response), device=sequence.device), index]
        return self.output(hidden)


def pack(context, structured, device, selected=None):
    rows = np.arange(len(context.tokens))
    if selected is None:
        k = context.actions.shape[1]
        tokens = np.repeat(context.tokens, k, axis=0)
        atoms = context.atoms.reshape(-1, 4, 4)
        actions = context.actions.reshape(-1, 3)
        tables = np.repeat(public_semantics(context.tokens), k, axis=0) if structured else None
    else:
        tokens = context.tokens
        atoms = context.atoms[rows, selected]
        actions = context.actions[rows, selected]
        tables = public_semantics(tokens) if structured else None
    table = np.empty((len(tokens), 0), dtype=np.float32) if tables is None else tables.astype(np.float32)
    return (torch.as_tensor(tokens, dtype=torch.long, device=device), torch.as_tensor(atoms, device=device),
            torch.as_tensor(actions, device=device), torch.as_tensor(table, device=device))


def fit_grammar(log, kind, width, seed, plan, work, *, device="cpu", precision="fp32", interrupt_after=None):
    if type(log) is not GrammarLog:
        raise TypeError("fitting requires verified factual logged actions, never counterfactual outcomes")
    device = torch.device(device)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed+977)
    model = GrammarModel(kind, width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, plan["steps"], eta_min=plan["lr"]*.15)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    context = log.context
    inputs = pack(context, kind in {"G1", "G2"}, device, log.executed)
    labels = torch.as_tensor(log.observed, dtype=torch.float32, device=device)
    digest = stable_digest(context.tokens, context.atoms, context.actions, log.executed, log.observed)
    signature = dict(kind=kind, width=width, seed=seed, dataset=digest, precision=precision, plan=plan)
    indices = torch.arange(len(labels))
    train, valid = indices[indices % 8 != 0], indices[indices % 8 == 0].to(device)
    latest = Path(work)/"latest.pt"
    start, best, curve = 0, float("inf"), []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"checkpoint signature mismatch at {latest}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        start, best, curve = state["step"], state["best"], state["curve"]
    stop = min(plan["steps"], interrupt_after) if interrupt_after else plan["steps"]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    wall, cpu = time.perf_counter(), time.process_time()
    for step in range(start+1, stop+1):
        model.train()
        ix = train[torch.randint(len(train), (plan["batch"],), generator=sampler)].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != "fp32"):
            predicted = model(*(t[ix] for t in inputs))
        loss = F.binary_cross_entropy_with_logits(predicted.float(), labels[ix])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step == stop or step % plan["report_every"] == 0:
            model.eval()
            with torch.no_grad():
                value = float(F.binary_cross_entropy_with_logits(model(*(t[valid] for t in inputs)), labels[valid]))
            if not np.isfinite(value):
                raise ArithmeticError(f"nonfinite grammar validation score for {kind}")
            curve.append([step, float(loss.detach()), value])
            improved = value < best
            best = min(best, value)
            state = {"signature": signature, "step": step, "best": best, "curve": curve, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "rng": checkpoint_rng(sampler, device)}
            atomic_checkpoint(latest, state)
            if improved:
                atomic_checkpoint(latest.with_name("best.pt"), state)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter()-wall
    profile = {"parameters": sum(p.numel() for p in model.parameters()), "optimizer_steps": max(stop, start),
               "new_updates": max(0, stop-start), "processed_rows": max(0, stop-start)*plan["batch"],
               "verified_logged_rows": len(labels), "unique_training_rows": len(train), "cpu_seconds": time.process_time()-cpu,
               "wall_seconds": elapsed, "cuda_synchronized_fit_seconds": elapsed if device.type == "cuda" else None,
               "cuda_peak_mib": torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
               "checkpoints": [str(latest), str(latest.with_name("best.pt"))], "trace": curve,
               "state_sha256": state_hash(model), "dataset_sha256": digest, "model_family": kind, "width": width}
    return model.eval(), profile


@torch.inference_mode()
def predict_grammar(model, context):
    if type(context) is not GrammarContext:
        raise TypeError("inference requires only public context and candidate descriptors")
    device = next(model.parameters()).device
    inputs = pack(context, model.kind in {"G1", "G2"}, device)
    n, k = context.actions.shape[:2]
    predictions = torch.cat([model(*(t[i:i+512] for t in inputs)).float().sigmoid().cpu()
                             for i in range(0, n*k, 512)]).numpy().reshape(n, k, 2)
    predictions[context.actions[..., 1] > 0, 1] = 0.
    return predictions
