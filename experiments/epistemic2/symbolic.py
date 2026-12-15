"""A compact, autoregressive, discriminative MLP on the same public fields."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .decoding import Decoder, Grammar
from .panels import Input


def numeric(c):
    # Effect contrasts for action 0 and 3. No access to the latent state or factors.
    z = c.rare / 1000
    return (
        *c.bits,
        int(c.action == 0),
        int(c.action == 3),
        int(c.probe == 1),
        int(c.probe == 2),
        math.log(z / (1 - z)) / 4,
        c.copy / 100,
        *(b for pair in c.panels for b in pair),
    )


def tables(splits):
    return {k: [Input(c, numeric(c), "numeric") for c in rows] for k, rows in splits.items()}


class Symbolic(Decoder):
    """Small supervised or sampled MLP. Local kernels share weights across panels."""

    def __init__(self, k=0, width=48):
        super().__init__()
        self.grammar = Grammar(((2, 3, 4, 5), (6, 7), (8, 9)) + ((10, 11, 12, 13),) * k, 1, 0)
        self.body = nn.Sequential(
            nn.Linear(10 + 2 * k, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.mech = nn.Linear(width, 4)
        self.sev = nn.Linear(width, 8)
        self.dep = nn.Linear(width, 16)
        self.k = k
        self.risk_head = nn.Linear(width, 1)
        if k:
            self.local = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, 16 * 4))

    def encode(self, observations):
        x = self.mech.weight.new_tensor(observations)
        return x, self.body(x)

    def risk(self, contexts):
        return self.risk_head(self.encode(contexts)[1]).flatten()

    def conditional(self, x):
        if self.k == 0:
            raise ValueError("no local panels")
        pair = x[:, 10:].view(len(x), self.k, 2)
        cov = torch.cat(
            [
                x[:, 9, None, None].expand(-1, self.k, 1),
                pair,
                F.one_hot((pair[:, :, 0] * 2 + pair[:, :, 1]).long(), 4).float(),
            ],
            -1,
        )
        return self.local(cov).view(len(x), self.k, 16, 4)

    def logits(self, contexts, prefix):
        n, g, t = prefix.shape
        x, b = self.encode(contexts)
        rows = [self.mech(b)[:, None, :].expand(n, g, 4)]
        sample = torch.arange(n, device=x.device)[:, None]
        if t:
            mech = prefix[..., 0]
            rows.append(self.sev(b).view(n, 4, 2)[sample, mech])
        if t > 1:
            pair = 2 * mech + prefix[..., 1]
            rows.append(self.dep(b).view(n, 8, 2)[sample, pair])
        if t > 2:
            root = 2 * pair + prefix[..., 2]
            logits = self.conditional(x)
            rows.extend(logits[:, i][sample, root] for i in range(t - 2))
        return rows
