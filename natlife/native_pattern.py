"""A learned, value-specific recurrent write gate for the last fast MLP.

Slower score and current-episode score share a state. Calendar similarity
comes from the second soft cue, never a caller-provided label. A zero-memory
response is learned in the same embedding frame as positive memories.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .native_plastic import CHANNELS
from .native_trace import STEPS

HIDDEN = 16
FIELDS_OUT = ("pattern", "latest", "retain")


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.update = nn.GRUCell(3, HIDDEN)
        self.rank = nn.Sequential(nn.Linear(HIDDEN + 1, 24), nn.SiLU(), nn.Linear(24, len(FIELDS_OUT)))
        self.empty = nn.Parameter(torch.zeros(STEPS, CHANNELS))

    def step(self, previous, same, overlap, certainty):
        # Only competitors at the same semantic address are presented here.
        x = torch.stack([same, overlap, certainty], -1)
        return self.update(x, previous)

    def score(self, state, days):
        return self.rank(torch.cat([state, (torch.log1p(days) / 3).unsqueeze(-1)], -1))

    def trajectory(self, evidence, delay):
        h = evidence.new_zeros((len(evidence), HIDDEN))
        scores = []
        for step in evidence.unbind(1):
            h = self.step(h, *step.unbind(-1))
            scores.append(self.score(h, delay))
        return torch.stack(scores, 1)


def exercise(rng, batch=96, steps=8):
    """Teaching simulation. A conflicting observation applies to another value.
    Clock horizons are chosen for a synthetic fast/slow retention experiment.
    """

    def draw():
        return torch.rand(batch, steps, generator=rng)

    # Non-consecutive returns to an earlier date are allowed. Same versus
    # different is an imperfect embedding measurement, not an equality bit.
    date = torch.randint(0, 6, (batch, steps), generator=rng)
    date[:, 1::2] = torch.where(draw()[:, 1::2] < 0.42, date[:, ::2][:, : steps // 2], date[:, 1::2])
    same = draw() < 0.64
    same[:, 0] = True
    labels = (F.one_hot(date, 6) * same.unsqueeze(-1)).cumsum(1)
    seen = (labels > 0).sum(-1)
    repeated = labels.gather(-1, date.unsqueeze(-1)).squeeze(-1) > 1
    overlap = torch.where(repeated & same, 0.83 + draw() * 0.28, (draw() - 0.5) * 0.38)
    strength = 0.72 + 0.28 * draw()
    agree = torch.where(same, 0.93 + 0.07 * draw(), draw() * 0.4)
    data = torch.stack([agree, overlap, strength], -1)
    delay = torch.randint(0, 140, (batch,), generator=rng).float()
    delay[: batch // 2] = 0
    delay[batch // 2 : batch * 3 // 4] %= 12
    valid = delay[:, None] < torch.where(seen >= 2, 84.0, 5.0)
    targets = torch.stack([(seen >= 2) & valid, same & valid, valid], -1).float()
    return data, delay, targets
