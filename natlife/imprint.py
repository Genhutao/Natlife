"""Causal fast-weight update for a single active concept.

Only scalar observations and the strength already carried by a direction enter
the learned optimizer. No subject, answer, calendar identifier or user text is
a model feature. An observation on the same day has zero training mass.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Imprint(nn.Module):
    def __init__(self):
        super().__init__()
        self.rule = nn.Sequential(
            nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2)
        )

    def forward(self, previous, count, gap, impact, reliability, corrected, burden):
        gap = gap.float().clamp(0, 365)
        load = burden.float().clamp(0, 1e5)
        x = torch.stack(
            (
                previous,
                count.float().log1p() / 2,
                gap.log1p() / 3,
                impact,
                reliability,
                corrected.float(),
                load.log1p() / 6,
            ),
            dim=-1,
        )
        write, forgetting = self.rule(x).unbind(-1)
        elapsed = (gap / 30 + load / 1800).log1p()
        prior = previous * torch.exp(-F.softplus(forgetting) * elapsed)
        rate = 0.04 + 0.95 * write.sigmoid()
        return prior + rate * (1.0 - prior), prior, rate

    @classmethod
    def load(cls, name="n1_incremental"):
        from .neural_dialogue import restore

        ck = restore(name)
        if ck.get("schema") != 1:
            raise ValueError("incompatible imprint")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    def update(self, vector, previous, count, gap, impact, reliability, corrected, burden):
        start = vector.new_zeros(()) if previous is None else previous.norm()
        args = [
            start,
            *[vector.new_tensor(float(x)) for x in (count, gap, impact, reliability, corrected, burden)],
        ]
        _, prior, rate = self(*args)
        base = (
            torch.zeros_like(vector) if previous is None else previous * (prior / start.clamp_min(1e-8))
        )
        return (base + rate * (vector - base)).detach().clone()
