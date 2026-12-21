"""Let retracted evidence and day boundaries modify the affect trace before decision."""

from dataclasses import replace

import torch
from torch import nn

from .dialogue_state import SIGNALS, TRACKS, Deliberation


class Revisions(Deliberation):
    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, signal, state, ablate="", *, affect=None, boundary=None):
        if boundary is None:
            boundary = signal.new_zeros((len(signal), 3))
        action = self.temporal(boundary)
        gates = action.sigmoid()
        index = TRACKS.index("affect")
        tracks = torch.arange(len(TRACKS), device=signal.device)
        keep = 1 - gates[:, :1] * (tracks[None, :] == index).float()
        prior = replace(state, traces=state.traces * keep[:, :, None])
        observation = signal if affect is None else affect
        other = (torch.arange(len(SIGNALS), device=signal.device) == SIGNALS.index("other")).float()[
            None
        ]
        observation = observation * (1 - gates[:, 1:]) + other * gates[:, 1:]
        d = super().forward(signal, prior, ablate, affect=observation)
        return replace(d, update=d.update * keep)


def context(previous, day, signal):
    return torch.tensor(
        [
            [
                float(previous is not None and day > previous.day),
                float(signal == "retract"),
                float(signal == "past_report"),
            ]
        ]
    )
