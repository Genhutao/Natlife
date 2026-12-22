"""A learned, sign-symmetric optimizer for sparse personal utility weights.

One scalar projection per active context, action and criterion. The predictor
never receives a word, date, person, action id or outcome history. Advancing
time and interference relax a weight towards an uninformative prior.
"""

import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = ("experience", "predictive", 1)


class Optimizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.decay = nn.Sequential(nn.Linear(3, 20), nn.SiLU(), nn.Linear(20, 2))
        self.innovation = nn.Sequential(
            nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def predict(self, weight, gap, burden):
        age = gap.float().clamp(0, 730) / 30.0
        load = burden.float().clamp(0, 25000) / 1200.0
        factors = torch.stack((weight.abs(), age.log1p(), load.log1p()), dim=-1)
        a, b = F.softplus(self.decay(factors)).unbind(-1)
        return weight * torch.exp(-(age * a + load * b))

    def forward(self, weight, gap, burden, outcome, reliability):
        prior = self.predict(weight, gap, burden)
        agreement = prior * outcome
        x = torch.stack((agreement, prior.abs(), reliability, (prior - outcome).abs()), dim=-1)
        rate = self.innovation(x).squeeze(-1).sigmoid()
        posterior = prior + rate * (outcome - prior)
        return posterior, prior, rate

    @classmethod
    def load(cls, name="n1_outcome_update_trace"):
        from .neural_dialogue import restore

        state = restore(name)
        if state["schema"] != SCHEMA:
            raise ValueError("incompatible outcome learner")
        net = cls()
        net.load_state_dict(state["model"])
        return net.eval()
