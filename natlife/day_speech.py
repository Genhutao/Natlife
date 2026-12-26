"""A learned update to speech acts, independent of native address and value projections."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .native_trace import WIDTH, Mixer, Predictions

VERSION = "acts1"
GATED = "acts2"


class Speech(nn.Module):
    """Separate local features for the outer request and any embedded statement."""

    def __init__(self, classes):
        super().__init__()
        self.project = nn.Linear(2 * WIDTH, WIDTH)
        self.blocks = nn.ModuleList(Mixer(d) for d in (1, 1, 2, 4))
        self.norm = nn.LayerNorm(WIDTH)
        self.attend = nn.Linear(WIDTH, 4)
        self.read = nn.Sequential(
            nn.Linear(4 * WIDTH, WIDTH), nn.SiLU(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, classes)
        )
        # An untrained branch cannot modify existing decisions.
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, item, features):
        mask = item.context.ne(0).unsqueeze(-1)
        char = features[item.parts].sum(2) / item.parts.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        x = self.project(torch.cat((char, features[item.context]), -1))
        x = F.dropout(x, 0.11, self.training) * mask
        for layer in self.blocks:
            x = layer(x, mask)
        x = self.norm(x)
        attention = self.attend(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        return self.read((attention @ x).flatten(1))


class Scoped(nn.Module):
    """The stored base keeps producing all memory coordinates, including dates."""

    def __init__(self, reader, version=VERSION):
        super().__init__()
        self.reader = reader.requires_grad_(False).eval()
        if version not in (VERSION, GATED):
            raise ValueError("unrecognized architecture")
        self.version = version
        self.speech = Speech(reader.role.out_features + (version == GATED))

    def train(self, mode=True):
        super().train(mode)
        self.reader.eval()
        return self

    @property
    def lift(self):
        return self.reader.lift

    def values(self, *args, **kwargs):
        return self.reader.values(*args, **kwargs)

    def combine(self, prior, predicted):
        if self.version == VERSION:
            return prior + predicted
        # The final class delegates to the calibrated prior. New evidence
        # need not overcome unbounded logits from a confident prior error.
        choice = predicted.log_softmax(-1)
        return torch.logaddexp(choice[:, :-1], choice[:, -1:] + prior.log_softmax(-1))

    def forward(self, item):
        base = self.reader(item)
        residual = self.speech(item, self.reader.features)
        return Predictions(self.combine(base.role, residual), base.field, base.spans, base.cue)
