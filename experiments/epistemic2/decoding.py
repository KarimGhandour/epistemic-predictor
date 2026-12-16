"""Constrained terminal measures. Never include prompt loss or divide by length."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    """A frozen linear map plus a float32 low rank update on the same device."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError("invalid adapter")
        self.base = base.requires_grad_(False)
        self.enabled = True
        self.scale = alpha / rank
        device = base.weight.device
        self.left = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=torch.float32, device=device)
        )
        self.right = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32, device=device)
        )
        nn.init.kaiming_uniform_(self.left, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        with torch.autocast(device_type=x.device.type, enabled=False):
            change = F.linear(F.linear(x.float(), self.left), self.right) * self.scale
        return y + change.to(y.dtype)


@contextmanager
def reference(model):
    adapters = [(m, m.enabled) for m in model.modules() if isinstance(m, Adapter)]
    try:
        for m, _ in adapters:
            m.enabled = False
        with torch.no_grad():
            yield
    finally:
        for m, old in adapters:
            m.enabled = old


def attach(model, rank=8, alpha=16, layers=8, targets=("q_proj", "v_proj")):
    stack = model.model.layers
    if not 0 < layers <= len(stack) or not targets or len(set(targets)) != len(targets):
        raise ValueError("invalid layer or target request")
    model.requires_grad_(False)
    for block in stack[-layers:]:
        for name in targets:
            parent = (
                block.self_attn if name in {"q_proj", "k_proj", "v_proj", "o_proj"} else block.mlp
            )
            if not isinstance(getattr(parent, name, None), nn.Linear):
                raise ValueError("projection unavailable")
            setattr(parent, name, Adapter(getattr(parent, name), rank, alpha))
    model.eval()  # also when differentiating: no dropout-induced behavior mismatch
    if len({p.device for p in model.parameters()}) != 1:
        raise ValueError("mixed devices")
    return model


@dataclass(frozen=True)
class Grammar:
    slots: tuple[tuple[int, ...], ...]
    eos: int
    pad: int

    def __post_init__(self):
        if not self.slots or any(
            len(set(row)) != len(row)
            or len(row) < 2
            or self.eos in row
            or self.pad in row
            or min(row) < 0
            for row in self.slots
        ):
            raise ValueError("invalid grammar or non-unique action tokens")

    @property
    def size(self):
        return math.prod(map(len, self.slots))

    def unpack(self, h):
        if (h < 0).any() or (h >= self.size).any():
            raise ValueError("invalid terminal")
        digits = []
        for row in reversed(self.slots):
            digits.append(h % len(row))
            h = h // len(row)
        return torch.stack(digits[::-1], -1)

    def encode(self, digits):
        if digits.shape[-1] > len(self.slots):
            raise ValueError("excess tokens")
        return torch.stack(
            [
                digits.new_tensor(row)[digits[..., i]]
                for i, row in enumerate(self.slots[: digits.shape[-1]])
            ],
            -1,
        )


def log_policies(logits, temp=1.0, eps=0.0):
    if not (temp > 0 and math.isfinite(temp) and 0 <= eps <= 1):
        raise ValueError("invalid behavior mixture")
    # Scoring always uses the untempered grammar conditional distribution.
    logp = F.log_softmax(logits.float(), dim=-1)
    if temp == 1 and eps == 0:
        return logp, logp
    tempered = F.log_softmax(logits.float() / temp, dim=-1)
    if eps == 0:
        return logp, tempered
    mix = torch.logaddexp(
        tempered + (math.log1p(-eps) if eps < 1 else -math.inf),
        logp.new_tensor(math.log(eps / logp.shape[-1])),
    )
    return logp, mix


def gather(logp, digit):
    return logp.gather(-1, digit[..., None]).squeeze(-1)


class Decoder(nn.Module):
    """Core interface. Each batch is a list of public contexts, draws shape [B,G]."""

    def score(self, contexts, h, temp=1.0, eps=0.0, *, trace=None):
        digits = self.grammar.unpack(h)
        rows = self.logits(contexts, digits[..., :-1])
        target, behavior = [], []
        for j, row in enumerate(rows):
            lq, lb = log_policies(row, temp, eps)
            if trace is not None:
                trace.append((lq.detach(), lb.detach()))
            target.append(gather(lq, digits[..., j]))
            behavior.append(gather(lb, digits[..., j]))
        # Only EOS is available after the final slot, hence log probability zero.
        return torch.stack(target, -1).sum(-1), torch.stack(behavior, -1).sum(-1)

    def next_logits(self, contexts, prefix):
        return self.logits(contexts, prefix)[-1]

    @torch.no_grad()
    def sample(self, contexts, g, gen, temp=1.0, eps=0.0, *, trace=None):
        if g < 1:
            raise ValueError("empty group")
        device = next(self.parameters()).device
        ids = torch.zeros(len(contexts), g, dtype=torch.long, device=device)
        target = torch.zeros_like(ids, dtype=torch.float32)
        behavior = torch.zeros_like(target)
        prefix = ids[..., None][..., :0]
        for j, slot in enumerate(self.grammar.slots):
            # A single prompt prefill suffices when no output tokens exist yet.
            row = self.next_logits(contexts, prefix if j else prefix[:, :1])
            lp, lb = log_policies(row, temp, eps)
            if trace is not None:
                trace.append((lp.expand(-1, g, -1), lb.expand(-1, g, -1)))
            digit = torch.multinomial(
                lb.exp().reshape(-1, len(slot)), 1 if j else g, replacement=True, generator=gen
            ).reshape_as(ids)
            target += gather(lp.expand(-1, g, -1), digit)
            behavior += gather(lb.expand(-1, g, -1), digit)
            ids = ids * len(slot) + digit
            prefix = torch.cat([prefix, digit.unsqueeze(-1)], -1)
        return ids, target, behavior


class CausalDecoder(Decoder):
    """Llama/Qwen2 right-padded batch. Project only allowed rows at decision positions."""

    def __init__(self, lm, grammar):
        super().__init__()
        self.lm = lm
        self.grammar = grammar
        if lm.config.model_type not in {"llama", "qwen2"} or lm.lm_head.bias is not None:
            raise ValueError("unqualified backbone")
        self.risk_head = nn.Linear(lm.config.hidden_size, 1, device=lm.lm_head.weight.device)

    def hidden(self, contexts, prefix):
        device = prefix.device
        b, g, n = prefix.shape
        if b != len(contexts) or any(len(x) == 0 for x in contexts):
            raise ValueError("invalid prompts")
        prompts = [torch.as_tensor(x, dtype=torch.long, device=device) for x in contexts]
        lengths = prefix.new_tensor([len(x) for x in contexts]).repeat_interleave(g)
        # Right padding only. A pad token may have the same ID as the forced EOS.
        padded = nn.utils.rnn.pad_sequence(
            prompts, batch_first=True, padding_value=self.grammar.pad
        )
        ids = F.pad(padded.repeat_interleave(g, dim=0), (0, n), value=self.grammar.pad)
        positions = lengths[:, None] + torch.arange(n + 1, device=device)[None, :] - 1
        if n:
            ids.scatter_(1, positions[:, 1:], self.grammar.encode(prefix).reshape(b * g, n))
        attn = torch.arange(ids.shape[1], device=device)[None, :] < (lengths + n)[:, None]
        out = self.lm.model(input_ids=ids, attention_mask=attn.long(), use_cache=False)
        batch = torch.arange(b * g, device=device)[:, None]
        return out.last_hidden_state[batch, positions].reshape(b, g, n + 1, -1)

    def logits(self, contexts, prefix):
        states = self.hidden(contexts, prefix)
        return [
            F.linear(states[:, :, i].float(), self.lm.lm_head.weight[list(row)].float())
            for i, row in enumerate(self.grammar.slots[: states.shape[2]])
        ]

    def risk(self, contexts):
        empty = torch.empty(
            len(contexts), 1, 0, dtype=torch.long, device=self.risk_head.weight.device
        )
        return self.risk_head(self.hidden(contexts, empty)[:, 0, 0].float()).flatten()


class PrefixDecoder(CausalDecoder):
    """Evaluate each possible prefix once per prompt in canonical radix order.

    Both no-grad sampling and independent gradient rescoring use B x (1,4,8)
    rows. Never branch on future digits, duplicates or group width.
    """

    def next_logits(self, contexts, prefix):
        b, _, depth = prefix.shape
        radices = tuple(map(len, self.grammar.slots))
        if radices != (4, 2, 2) or depth >= len(radices):
            raise ValueError("unqualified prefix grammar")
        count = math.prod(radices[:depth])
        stride = self.grammar.size // count
        ids = torch.arange(count, device=prefix.device) * stride
        grid = self.grammar.unpack(ids)[:, :depth].expand(b, -1, -1)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            states = self.hidden(contexts, grid)[:, :, -1]
        allowed = list(self.grammar.slots[depth])
        with torch.autocast(device_type=prefix.device.type, enabled=False):
            logits = F.linear(states.float(), self.lm.lm_head.weight[allowed].float())
        index = prefix.new_zeros(prefix.shape[:2])
        for j in range(depth):
            index = index * radices[j] + prefix[..., j]
        return logits.gather(1, index.unsqueeze(-1).expand(-1, -1, len(allowed)))

    def logits(self, contexts, prefix):
        return [self.next_logits(contexts, prefix[..., :j]) for j in range(prefix.size(-1) + 1)]


def trie_scores(forward, prompts, paths, eos, pad):
    """Reference for variable-length paths, including prefixes where EOS competes."""
    if len(paths) != len(prompts) or len(set(paths)) != len(paths):
        raise ValueError("one prompt per distinct test path")
    allowed = {}
    for path in paths:
        if not path or path[-1] != eos or eos in path[:-1]:
            raise ValueError("invalid EOS")
        for i, tok in enumerate(path):
            allowed.setdefault(path[:i], set()).add(tok)
    if any(not p for p in prompts):
        raise ValueError("empty prompt")
    ids = [torch.tensor(list(x) + list(y)) for x, y in zip(prompts, paths, strict=True)]
    seq = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad)
    mask = torch.arange(seq.shape[1])[None, :] < torch.tensor([len(a) for a in ids])[:, None]
    out = forward(seq, mask.long()).float()
    scores = []
    for i, path in enumerate(paths):
        lp = 0.0
        for j, v in enumerate(path):
            options = sorted(allowed[path[:j]])
            lp = lp + out[i, len(prompts[i]) + j - 1, options].log_softmax(-1)[options.index(v)]
        scores.append(lp)
    return torch.stack(scores)


def expand_aliases(log_mass, objects, log_backward):
    """A normalized conditional serialization given each object preserves its mass.

    This is for qualified multiple-path grammars. The training interface instead
    uses one fixed canonical path for each discrete object.
    """
    if log_mass.ndim != 1 or objects.ndim != 1 or objects.shape != log_backward.shape:
        raise ValueError("one object index and backward probability per path")
    if set(objects.tolist()) != set(range(len(log_mass))):
        raise ValueError("missing object or invalid path")
    for i in range(len(log_mass)):
        z = torch.logsumexp(log_backward[objects == i].double(), 0)
        if not torch.isfinite(z) or abs(z) > 1e-6:
            raise ValueError("backward probabilities must sum to one for every object")
    return log_mass[objects] + log_backward
