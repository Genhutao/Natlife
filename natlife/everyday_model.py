"""Short focus over the previous episode can complete an elliptical question."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .exchange_model import FORMS, ExchangeReader
from .fact_model import LENGTH, OUTCOMES
from .neural_dialogue import restore
from .participant_model import ParticipantRead


@dataclass(frozen=True)
class ShortRead(ParticipantRead):
    attend_previous: torch.Tensor


class ConversationalReader(ExchangeReader):
    keep_questions = True

    def __init__(self, d=64):
        super().__init__(d)
        self.focus_score = nn.Linear(d, 3)
        self.focus_gate = nn.Sequential(nn.Linear(6 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, 1))
        self.focus_key = nn.Linear(d, 32)
        self.focus_delta = nn.Sequential(nn.Linear(5 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        nn.init.constant_(self.focus_gate[-1].bias, -2)

    def read(self, m, q, lag, *, ablate=""):
        # Questions and assertions use precisely the same episodic features. Resolve
        # the omitted subject only from the nearest valid row, never a target span.
        valid = m.valid.any(2)
        select = lag.float().masked_fill(~valid, 1e6).argmin(1)
        idx = select[:, None, None, None].expand(-1, 1, m.key.size(2), m.key.size(3))
        prior = m.key.gather(1, idx).squeeze(1)
        available = m.valid.float().gather(1, idx[:, :, :, 0]).squeeze(1)

        def pool(x, active):
            weights = (
                self.focus_score(x).masked_fill(~active[:, :, None], -1e4).transpose(1, 2).softmax(-1)
            )
            return (weights @ x).flatten(1)

        response = pool(prior, available > 0.5)
        demand = pool(q.key, q.valid)
        z = self.focus_gate(torch.cat((response, demand), -1))
        same = (
            q.tokens[:, :, None] == m.tokens.gather(1, idx[:, :, :, 0]).squeeze(1)[:, None, :]
        ).float()
        related = self.focus_key(q.key) @ self.focus_key(prior).transpose(1, 2) * 32 ** (-0.5)
        related = (related + same * 2.0).masked_fill(available[:, None, :] < 0.5, -1e4)
        previous = related.softmax(-1) @ prior
        current = torch.cat((q.key, previous, response[:, None].expand(-1, q.key.size(1), -1)), dim=-1)
        residual = z[:, None].sigmoid() * self.focus_delta(current)
        if ablate in ("history", "focus", "concept"):
            residual = residual * 0
        result = super().read(m, replace(q, key=q.key + residual), lag, ablate=ablate)
        return ShortRead(**vars(result), attend_previous=z[:, 0])

    def extra_loss(self, out, rows):
        focus = torch.tensor([float(r.family.endswith(("_follow", "_contrast"))) for r in rows])
        return super().extra_loss(out, rows) + 0.25 * F.binary_cross_entropy_with_logits(
            out.attend_previous, focus, pos_weight=focus.new_tensor(2.5)
        )


def load_everyday(name="n1_everyday"):
    a = restore(name)
    if (a["length"], a["outcomes"], a["forms"]) != (LENGTH, OUTCOMES, FORMS):
        raise ValueError("wrong everyday reader")
    model = ConversationalReader(a["d"])
    model.load_state_dict(a["model"])
    return model.eval()
