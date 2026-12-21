"""Attend to relations between parts of the question, and train invariance to rewording."""

import torch
from torch import nn
from torch.nn import functional as F

from .phase_program import PhaseProgram


class Relate(nn.Module):
    """Bidirectional refinement of the question before any answer tokens are generated."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.read = nn.Linear(d, 3 * d)
        self.write = nn.Linear(d, d)
        self.contract = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.SiLU(), nn.Linear(3 * d, d)
        )

    def forward(self, x, valid):
        q, k, v = (
            y.reshape(*y.shape[:2], 4, -1).transpose(1, 2) for y in self.read(self.norm(x)).chunk(3, -1)
        )
        mask = valid[:, None, None, :]
        if x.device.type == "privateuseone":
            scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
            update = scores.masked_fill(~mask, -1e4).softmax(-1) @ v
        else:
            update = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.write(update.transpose(1, 2).reshape_as(x))
        return x + self.contract(x)


class VarietyProgram(PhaseProgram):
    """Preserve the exact v1 checkpoint behavior. Its extra modules were bypassed in read_parts."""

    def __init__(self, words, config, hidden):
        super().__init__(words, config, hidden)
        d = hidden
        self.relational = nn.ModuleList([Relate(d) for _ in range(2)])
        self.context = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d))
        self.aggregate = nn.Linear(d, 4)
        self.question = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)
        )
        self.influence = nn.Linear(2 * d, d)
        nn.init.constant_(self.influence.bias, -2.0)
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def checkpoint(self):
        return dict(super().checkpoint(), architecture="variety-v1")


class LinkedProgram(VarietyProgram):
    """Train the bidirectional path and program presence together with the lexical writer."""

    learn_presence = True

    def planning(self, ids, lengths):
        (z, k, v, valid), aux, sketch = super().planning(ids, lengths)
        x = v
        for layer in self.relational:
            x = layer(x, valid)
        w = self.aggregate(x).masked_fill(~valid[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        summary = self.question((w @ x).flatten(1))
        correction = self.influence(torch.cat((z, summary), -1)).sigmoid() * summary
        dk, dv = self.context(x).chunk(2, -1)
        return (z + correction, k + dk, v + dv, valid), aux, sketch

    def checkpoint(self):
        return dict(super().checkpoint(), architecture="linked-v1")


def alignment(features):
    """Different phrasings of the same specification are adjacent during training."""
    if len(features) < 4 or len(features) % 2:
        raise ValueError("expected at least two pairs")
    h = F.normalize(features)
    logits = (h @ h.T) / 0.085
    positions = torch.arange(len(features), device=h.device)
    return F.cross_entropy(
        logits.masked_fill(positions[:, None] == positions[None], -1e4), positions ^ 1
    )
