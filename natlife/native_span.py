"""Bounded attention to the asserted portion of a new Adhara2 event.

Apart from the immediate call, there is no text buffer. Only the live
fast matrices carry an observation forward. The learner can delegate
single clauses, endorse an embedded statement, or reject a candidate.
"""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .native_coupled import Coupled
from .native_trace import WIDTH, batch

DECISIONS = ("unchanged", "selected", "unsupported")
NAME = "native_span_v6"
PARENT = "native_amendment_v5"


@dataclass(frozen=True)
class Proposal:
    decision: str
    probability: float
    start: int
    end: int

    def select(self, text):
        if self.decision == "unchanged":
            return text
        if self.decision == "selected" and 0 <= self.start < self.end <= len(text):
            return text[self.start : self.end]
        return ""


class AssertionScope(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.register_buffer("features", prior.features.detach(), persistent=False)
        self.null = nn.Parameter(prior.null.detach().clone())
        for part in ("input", "mixers", "norm", "pool", "reduce"):
            setattr(self, part, deepcopy(getattr(prior, part)))
        self.route = nn.Sequential(nn.Linear(WIDTH, 80), nn.SiLU(), nn.Linear(80, len(DECISIONS)))
        self.position = nn.Linear(4, WIDTH, bias=False)
        self.position.weight.data.mul_(0.055)
        self.global_read = nn.Linear(WIDTH, 64)
        self.local_read = nn.Linear(WIDTH, 64)
        self.pointer = nn.Linear(64, 3)
        self.requires_grad_(True)

    def forward(self, item):
        active = item.context.ne(0)
        active[:, 0] = True
        mask = active.unsqueeze(-1)
        char = (
            self.features[item.parts].sum(2) / item.parts.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        )
        positions = active.float().cumsum(1) - 1.0
        n = positions[:, -1:].clamp_min(1)
        coords = torch.stack(
            [positions / n, 1 - positions / n, positions.eq(1).float(), positions.eq(n).float()], 2
        )
        x = self.input(torch.cat([char, self.features[item.context]], -1)) + self.position(coords)
        x[:, 0] = self.null
        x = F.dropout(x, 0.065, self.training) * mask
        for op in self.mixers:
            x = op(x, mask)
        x = self.norm(x)
        weighted = self.pool(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(2) @ x
        h = self.reduce(weighted.flatten(1))
        raw = self.pointer(F.silu(self.local_read(x) + self.global_read(h)[:, None]))
        p = raw[:, :, :2].masked_fill(~mask, -1e4)
        return self.route(h), p[:, :, 0], p[:, :, 1], raw[:, :, 2]

    @torch.inference_mode()
    def select(self, item):
        z, left, right, _ = self(item)
        prob, key = z.softmax(1)[0].max(0)
        return Proposal(
            DECISIONS[int(key)], float(prob), int(left[0].argmax()) - 1, int(right[0].argmax())
        )


class Scoped(Coupled):
    def __init__(self, reader, scope):
        super().__init__(reader)
        self.scope = scope

    @torch.no_grad()
    def write(self, event):
        move = self.scope.select(batch(self.fw.tokenizer, [event]))
        fragment = move.select(event)
        if fragment:
            receipt = super().write(fragment)
        else:
            receipt = dict(
                role="none",
                confidence=0.0,
                fields=[],
                update=0.0,
                writes=[],
                status="other",
                status_confidence=round(move.probability, 5),
            )
        return dict(
            **receipt,
            selection=move.decision,
            selection_score=round(move.probability, 5),
            bounds=[move.start, move.end] if move.decision == "selected" else [],
        )
