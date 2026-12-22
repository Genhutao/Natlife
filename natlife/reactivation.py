"""Trainable, temporary reactivation of a sparse neighbourhood of a known address.

Only an attention coefficient can change. A read cannot add, relabel or move
an edge, alter the relative order of events, or become a new observation.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .growth_graph import Q, R
from .growth_language import EDGES, QUESTIONS

FIELDS = ("target", "age", "salience", "older", "newer", "support", "pressure", "effort")
MAX_STEPS = 4


class Reinstater(nn.Module):
    """Bidirectional cue propagation between already observed events.

    The conversational stream remains causal. Both directions here are over
    the small historical component visible at the current turn, never over
    future dialogue. A single transmission can reach only a neighbour.
    """

    def __init__(self, width=24):
        super().__init__()
        self.width = width
        self.encode = nn.Sequential(
            nn.Linear(len(FIELDS) + Q + R, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.recur = nn.Sequential(
            nn.Linear(4 * width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )
        self.read = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, features, links, valid, steps=MAX_STEPS):
        z = self.encode(features) * valid.unsqueeze(-1)
        h = torch.zeros_like(z)
        forward = links / links.sum(2, keepdim=True).clamp_min(1)
        reverse = links.transpose(1, 2)
        reverse = reverse / reverse.sum(2, keepdim=True).clamp_min(1)
        out = []
        for _ in range(steps):
            h = (self.recur(torch.cat([z, h, reverse @ h, forward @ h], -1))).tanh() * valid.unsqueeze(
                -1
            )
            out.append(self.read(torch.cat([z, h], -1)).squeeze(-1))
        return torch.stack(out, 1)

    @classmethod
    def load(cls, name="n1_reinstate"):
        from .neural_dialogue import restore

        ck = restore(name)
        if ck["schema"] != (FIELDS, QUESTIONS, EDGES, MAX_STEPS):
            raise ValueError("mismatched reactivation model")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()


def neighbourhood(x, same_value, effort):
    # Exact cue links and temporal ordering are available from Growth.
    # Similar objects with the same destination are separate sources.
    n = x.kind.shape[1]
    i = torch.arange(n, device=x.kind.device)
    valid = x.valid.float()
    pairs = valid[:, :, None] * valid[:, None, :]
    linked = x.link * pairs
    category = x.kind @ x.kind.transpose(1, 2)
    location = x.kind[:, :, :3].sum(-1)
    competition = torch.maximum(category, location[:, :, None] * location[:, None, :])
    neighbours = x.same * pairs
    other = (i[:, None] != i[None, :]).float()
    changed = neighbours * competition * (1 - same_value).clamp(0, 1)
    newer = (changed * (i[:, None] < i[None, :]).float()).amax(-1)
    older = (changed * (i[:, None] > i[None, :]).float()).amax(-1)
    repeat = (neighbours * category * same_value * other).sum(-1).clamp_max(3) / 3
    noise = (neighbours * other).sum(-1).clamp_max(8) / 8
    fields = torch.stack(
        (
            x.start,
            x.age.clamp(0, 64) / 24,
            x.impact,
            older,
            newer,
            repeat,
            noise,
            torch.ones_like(x.age) * effort,
        ),
        -1,
    )
    features = torch.cat((x.query[:, None, :].expand(-1, n, -1), x.kind, fields), -1)
    return features, linked, valid


@dataclass(frozen=True)
class Effort:
    steps: int
    energy: float

    def __post_init__(self):
        if type(self.steps) is not int or not 1 <= self.steps <= MAX_STEPS or not 0 < self.energy <= 1:
            raise ValueError("invalid retrieval effort")

    def project(self, net, signals, values):
        features, links, valid = neighbourhood(signals, values, self.energy)
        logits = net(features, links, valid, self.steps)[:, -1]
        change = logits.sigmoid() * valid
        # A finite gain on salience (bounded by one) is temporary. Original
        # timestamps, source IDs and contradiction scores stay the same.
        return signals._replace(impact=signals.impact + (1 - signals.impact) * change)


def sources(path):
    return tuple(dict.fromkeys((*path.sources, *path.evidence.support)))


def substantiated(path):
    return bool(
        path.settled
        and path.sources
        and path.words
        and len(path.relations) == len(path.words)
        and path.confidence >= 0.85
        and not (path.guessed or path.evidence.bounded or path.evidence.alternatives)
    )


@dataclass(frozen=True)
class Recollection:
    """One short-lived read budget and source certificate. No text or answer is cached."""

    key: tuple
    query: str
    turn: int
    day: int
    effort: Effort
    sources: tuple

    def matches(self, cue, day, turn):
        return bool(
            cue
            and self.key == cue.subject
            and self.query == cue.act
            and self.day == cue.day == day
            and self.turn <= cue.turn <= turn <= self.turn + 2
        )

    def confirm(self, graph, memory, cue, day, turn, without=""):
        if not self.matches(cue, day, turn) or without in ("effort", "focus"):
            return None
        path = graph.query(memory, cue.subject, cue.act, day, without, effort=self.effort)
        if not substantiated(path) or sources(path) != self.sources:
            return None
        return path

    def details(self):
        return dict(steps=self.effort.steps, energy=self.effort.energy, turn=self.turn)
