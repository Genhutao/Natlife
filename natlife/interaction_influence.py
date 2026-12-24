"""Learn how much a durable preference can bias the transient state.

The choice network still receives the same current perception and it alone
selects an action. Only the transient play channel receives this prior.
"""

import torch
from torch import nn

from .neural_dialogue import restore
from .willingness import ACTS, FEATURES

NAME = "n1_interaction_influence"
EXTRA = ("explicit", "eligible", "strength", "short_play", "repair")
SCHEMA = (ACTS, FEATURES, EXTRA)


class Influence(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(sum(map(len, SCHEMA)), 32),
            nn.SiLU(),
            nn.Linear(32, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        return self.gate(x).flatten()

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("different disposition schema")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def adjust(self, preference, attitude, memory, inputs, *, eligible, explicit):
        if preference.choice == "unknown":
            return memory, 0.0
        x = [
            *(float(a == attitude) for a in ACTS),
            *(float(inputs[k]) for k in FEATURES),
            float(explicit),
            float(eligible),
            float(preference.confidence),
            *memory,
        ]
        strength = float(self(torch.tensor([x], dtype=torch.float)).sigmoid()[0])
        if strength < 0.90:
            return memory, 0.0
        desired = 0.85 if preference.choice == "play" else 0.0
        play = memory[0] + strength * (desired - memory[0])
        return (play, memory[1]), strength
