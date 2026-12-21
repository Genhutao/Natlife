"""Learn the expected durability of repeated, grounded concept bindings.

The retention objective is synthetic. The learned time scale has no biological
interpretation. All projections act on state, never on stored utterances.
"""

import torch
from torch import nn
from torch.nn import functional as F


class Durability(nn.Module):
    def __init__(self):
        super().__init__()
        self.horizon = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.penalty = nn.Parameter(torch.tensor([-4.0, -4.0]))
        self.calibration = nn.Parameter(torch.tensor(1.5))

    def forward(self, history, age, interference):
        # Monotone elapsed-time & interference costs keep an unrefreshed
        # concept from reappearing simply because it became older.
        limit = self.horizon(history).squeeze(-1)
        penalty = F.softplus(self.penalty)
        consumed = (age.float() * penalty[0] + interference.float() * penalty[1]).log1p()
        return (limit - consumed) * F.softplus(self.calibration)

    @classmethod
    def load(cls, name="n1_durability"):
        from .neural_dialogue import restore

        state = restore(name)
        if state.get("schema") != 1:
            raise ValueError("invalid retention model")
        out = cls()
        out.load_state_dict(state["model"])
        return out.eval()


def features(days, span, impact, corrected, mean_gap, longest):
    return torch.stack(
        (
            days.float().log1p(),
            span.float().log1p() / 4,
            impact.float(),
            corrected.float(),
            mean_gap.float().log1p() / 3,
            longest.float().log1p() / 4,
        ),
        -1,
    )
