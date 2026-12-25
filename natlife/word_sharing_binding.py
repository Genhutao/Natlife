"""Bounded rank-one scene updates through the learned N1 concept space.

A mention selects the value. The trained transition supplies the write key.
An offer changes the address, a later question reads it. Neither operation
reinforces the original item's magnitude. Never stored in the profile.
"""

from dataclasses import dataclass, field
from math import exp

import torch
from torch.nn import functional as F

from .growth_language import WIDTH
from .timeline import decode, symbols
from .word_sharing import LIMIT, PHASE, STATE, Sharing, inputs, interpret, vector


class Confirm:
    """Consult the earlier reader only for a weak top hypothesis. Require
    agreement on all six decisions and, when used, both copy positions."""

    def __init__(self, primary, earlier):
        self.primary, self.earlier = primary, earlier

    @torch.inference_mode()
    def read(self, text, state):
        if not 0 < len(text) <= LIMIT:
            return
        args = (*inputs([text]), vector([state], STATE))
        y = self.primary(*args)
        direct = interpret(y)
        if direct or not int(y[0][0].argmax()):
            return direct
        z = self.earlier(*args)
        recalled = interpret(z)
        if not recalled:
            return
        width = 8 if recalled.source == "span" else 6
        if any(
            int(i[0].argmax()) != int(j[0].argmax()) for i, j in zip(y[:width], z[:width], strict=True)
        ):
            return
        return interpret(tuple((a + b) * 0.5 for a, b in zip(y, z, strict=True)))


def load(main, earlier):
    pair = Sharing.load(main)
    pair.reader = Confirm(pair.reader, Sharing.load(earlier).reader)
    return pair


def address(system, phase):
    net = system.sharing.reader.primary
    return F.normalize(net.outcome[-1].weight[-len(PHASE) + PHASE.index(phase)].detach(), dim=0)


@dataclass(frozen=True)
class Portion:
    key: torch.Tensor = field(repr=False, compare=False)
    value: torch.Tensor = field(repr=False, compare=False)
    origin: int
    since: float
    phase: str
    actor: int

    @classmethod
    @torch.inference_mode()
    def write(cls, system, text, origin, since, phase, actor):
        ids = tuple(symbols(text))
        if not ids or len(ids) > 4 * WIDTH or not text.isalnum():
            return
        graph = system.learning.graph
        value = torch.stack([graph.vector(ids[k : k + WIDTH]) for k in range(0, len(ids), WIDTH)])
        return cls(address(system, phase).clone(), value, origin, since, phase, actor)

    def move(self, system, phase):
        # Re-address the same rank-one value. A read cannot rewrite the value.
        return Portion(
            address(system, phase).clone(), self.value, self.origin, self.since, phase, self.actor
        )

    def strength(self, turn, now):
        age, elapsed = turn - self.origin, now - self.since
        return exp(-age / 7.5 - elapsed / 165) if 0 <= age < 9 and 0 <= elapsed < 210 else 0.0

    @torch.inference_mode()
    def recall(self, system, turn, now):
        scale = self.strength(turn, now)
        if scale < 0.13:
            return
        graph = system.learning.graph
        q = address(system, self.phase)
        match = float(q @ self.key)
        if match < 0.98:
            return
        read = self.value * (match * scale)
        parts = graph.recover(read)
        if any(not x or any(i < 8 for i in x) for x in parts):
            return
        if any(
            float(graph.vector(x) @ F.normalize(v, dim=0)) < 0.985
            for x, v in zip(parts, read, strict=True)
        ):
            return
        try:
            return decode(tuple(n for part in parts for n in part))
        except (UnicodeError, ValueError):
            return
