"""Synapses for repeated, explicit feedback on how a request was handled.

A role addresses one column. Each column predicts an independent signed
response to playful vs direct interaction at several learned time scales.
The readout sees no dates, episode tokens, action labels or past replies.
"""

import torch
from torch import nn

from .neural_dialogue import restore

NAME = "n1_interaction_synapses"
WIDTH = 8
VALUES = ("direct", "unknown", "play")


class Synapses(nn.Module):
    def __init__(self):
        super().__init__()
        self.speed = nn.Parameter(torch.linspace(-2.6, 1.2, WIDTH))
        self.retention = nn.Parameter(torch.linspace(-2.8, 1.6, WIDTH))
        self.readout = nn.Sequential(
            nn.Linear(WIDTH * 2, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3)
        )

    def age(self, weights, gap):
        # Learned half lives between a fraction of a day and about a month.
        decay = 0.018 + self.retention.sigmoid() * 1.4
        return weights * torch.exp(-decay * gap.reshape(-1, 1, 1))

    def revise(self, weights, gap, feedback):
        # Normalized online delta rule on an active column. The second
        # output predicts nonzero reinforcement, so a conflict is distinct
        # from an empty address. Zero denotes no observation.
        old = self.age(weights, gap)
        y = feedback.reshape(-1, 1)
        expected = torch.cat((y, y.abs()), 1).unsqueeze(2)
        return old + self.speed.sigmoid() * y.abs().unsqueeze(2) * (expected - old)

    def forward(self, weights, gap):
        state = self.age(weights, gap)
        return self.readout(state.flatten(1))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != (WIDTH, VALUES):
            raise ValueError("incompatible personal weights")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def decision(self, weights, gap):
        p, k = self(weights, torch.tensor([gap]))[0].softmax(0).max(0)
        return VALUES[int(k)], float(p)
