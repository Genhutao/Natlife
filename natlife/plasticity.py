"""Session-local online regression. The optimizer and the decision to generalize are learned."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Fast(NamedTuple):
    weight: torch.Tensor  # outcome x class, one independent row per class in this batch
    exposure: torch.Tensor  # novel observations and effective observation days
    hidden: torch.Tensor

    def clone(self):
        return Fast(*(t.clone() for t in self))


class Consolidator(nn.Module):
    """Meta-learn delta-rule updates and confidence. All names and answer dimensions are exchangeable."""

    width = 24

    def __init__(self):
        super().__init__()
        self.rate = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 1))
        self.step_cell = nn.GRUCell(8, self.width)
        self.transfer = nn.Sequential(nn.Linear(self.width + 6, 48), nn.SiLU(), nn.Linear(48, 1))
        self.fade = nn.Parameter(torch.tensor(-4.0))
        self.scale = nn.Parameter(torch.tensor(1.8))

    def start(self, targets):
        b = targets.shape[0]
        return Fast(
            torch.zeros_like(targets), targets.new_zeros((b, 2)), targets.new_zeros((b, self.width))
        )

    def observe(self, state, target, days, novel):
        """One SGD step on 1/2 ||W[class] - observed_outcome||^2. No gradient into shared weights at deployment."""
        weight, frequency, h = state
        changed = (days > 0).to(weight.dtype)
        counts = frequency + torch.stack((novel, novel * changed), 1)
        elapsed = (days / 7).clamp(0, 6)[:, None]
        prior = weight * torch.exp(-F.softplus(self.fade) * elapsed)
        agreement = (prior * target).sum(-1, keepdim=True)
        x = torch.cat(
            (
                frequency / 6,
                agreement,
                prior.amax(-1, keepdim=True),
                prior.sum(-1, keepdim=True),
                changed[:, None],
                elapsed,
            ),
            -1,
        )
        # Same observed member repeated verbatim supplies no new training target.
        eta = (0.10 + 0.43 * self.rate(x).sigmoid()) * novel[:, None]
        updated = prior + eta * (target - prior)
        features = torch.cat((x, eta), -1)
        cell = self.step_cell
        ir, iz, inn = F.linear(features, cell.weight_ih, cell.bias_ih).chunk(3, -1)
        hr, hz, hn = F.linear(h, cell.weight_hh, cell.bias_hh).chunk(3, -1)
        proposal = (inn + (ir + hr).sigmoid() * hn).tanh()
        h = h + novel[:, None] * (1 - (iz + hz).sigmoid()) * (proposal - h)
        return Fast(updated, counts, h)

    def predict(self, state, inactive):
        weight, n, h = state
        # A competitive second outcome should reduce confidence even if many observations agree.
        peak = weight.amax(1, keepdim=True)
        summary = torch.cat(
            (
                h,
                n / 6,
                peak,
                weight.sum(1, keepdim=True),
                weight.square().sum(1, keepdim=True),
                inactive[:, None] / 24,
            ),
            1,
        )
        logit = self.transfer(summary).squeeze(1)
        return weight * self.scale.exp(), logit

    @classmethod
    def load(cls):
        from .neural_dialogue import restore

        obj = cls()
        obj.load_state_dict(restore("n1_plastic")["model"])
        return obj.eval()
