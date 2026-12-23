"""A small recurrent social state in the same time domain as spontaneous speech.

This state carries source addresses and learned activations, never text.
No signal grants permission to take the floor.
"""

from dataclasses import dataclass
from math import exp

import torch
from torch import nn

from .dialogue_state import MOODS
from .neural_dialogue import restore

NAME = "n1_social_return"
MOVES = ("other", "affect", "bond", "invitation", "fresh", "event", "stop", "correction", "continue")
ANGLES = ("chat", "bond", "empathy", "delight", "episode", "fresh")
SOURCE = ("clear", "keep", "extend", "replace")
SIZE = len(MOODS) + 2
X = len(MOVES) + SIZE + 3


@dataclass(frozen=True)
class Thread:
    weights: tuple = (0.0,) * SIZE
    refs: tuple = ()
    personal: tuple = ()
    owner: int = 0
    updated: float = 0.0

    def affect(self):
        i = max(range(len(MOODS)), key=lambda j: self.weights[j])
        return MOODS[i] if self.weights[i] > 0.36 else "neutral"


class Continuity(nn.Module):
    def __init__(self):
        super().__init__()
        self.unit = nn.Sequential(nn.Linear(SIZE + X, 80), nn.SiLU(), nn.Linear(80, 64), nn.SiLU())
        self.store = nn.Linear(64, SIZE)
        self.credit = nn.Linear(64, len(SOURCE))
        self.express = nn.Linear(64, len(ANGLES))
        self.repeat = nn.Linear(64, 1)

    def forward(self, x, old):
        h = self.unit(torch.cat((x, old), -1))
        return self.store(h).sigmoid(), self.credit(h), self.express(h), self.repeat(h)

    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["schema"] != (MOVES, ANGLES, SOURCE, MOODS):
            raise ValueError("social schema changed")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def move(
        self,
        prior,
        kind,
        now,
        turn,
        *,
        mood="neutral",
        strength=0.93,
        refs=(),
        prior_message=False,
        seen=False,
    ):
        if mood not in MOODS:
            mood = "neutral"
        if prior.owner >= turn or turn - prior.owner > 3:
            prior = Thread()
        signal = [0.0] * SIZE
        if kind == "affect":
            signal[MOODS.index(mood)] = strength
        elif kind == "bond":
            signal[-2] = strength
        elif kind == "event":
            signal[-1] = strength
        recent = exp(-max(0.0, now - prior.updated) / 480.0)
        x = [float(kind == m) for m in MOVES] + signal + [recent, float(prior_message), float(seen)]
        h, credit, angle, repeat = self(
            torch.tensor([x], dtype=torch.float32), torch.tensor([prior.weights], dtype=torch.float32)
        )
        mode = SOURCE[int(credit.argmax())]
        old = prior.refs if mode in ("keep", "extend") else ()
        new = refs if mode in ("replace", "extend") else ()
        active = tuple(dict.fromkeys((*old, *new)))[-4:]
        personal = (
            prior.personal if kind in ("invitation", "bond", "continue") and mode != "clear" else ()
        )
        if kind == "bond":
            personal = (*personal, turn)[-2:]
        t = Thread(tuple(h[0].tolist()), active, personal, turn, now)
        return t, ANGLES[int(angle.argmax())], float(repeat.sigmoid().item()), mode
