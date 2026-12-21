"""A learned cursor over episode weights. Inference needs neither text nor a relation schema."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .growth_language import EDGES, QUESTIONS

R = len(EDGES)
Q = len(QUESTIONS)


class Signals(NamedTuple):
    # Binary equality kernels, or similarities of distributed concept keys.
    start: torch.Tensor  # B x T
    link: torch.Tensor  # B x T x T, value(i) reaches subject(j)
    same: torch.Tensor  # B x T x T, subject(i) addresses subject(j)
    kind: torch.Tensor  # B x T x R, episode predicate
    query: torch.Tensor  # B x Q
    age: torch.Tensor  # B x T, days since observation
    impact: torch.Tensor  # B x T, importance at observation
    valid: torch.Tensor  # B x T

    def without(self, part):
        if not part:
            return self
        if part not in self._fields:
            raise ValueError(part)
        return self._replace(**{part: torch.zeros_like(getattr(self, part))})


def signals(subjects, values, kind, query, start, age, impact, valid):
    return Signals(
        (subjects == start[:, None]).float(),
        (values[:, :, None] == subjects[:, None, :]).float(),
        (subjects[:, :, None] == subjects[:, None, :]).float(),
        F.one_hot(kind, R).float(),
        F.one_hot(query, Q).float(),
        age,
        impact,
        valid.bool(),
    )


class Cursor(nn.Module):
    """Even/odd logit channels learn to pursue an association or answer. The last logit abstains."""

    def __init__(self, width=64):
        super().__init__()
        self.competition = nn.Sequential(nn.Linear(2 * R + Q, 32), nn.SiLU(), nn.Linear(32, 1))
        self.score = nn.Sequential(
            nn.Linear(Q + R + 5, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        self.null = nn.Linear(Q, 1)

    def prepare(self, x):
        _, n, _ = x.kind.shape
        i = torch.arange(n, device=x.kind.device)
        context = torch.cat((x.query[:, None].expand(-1, n, -1), x.kind), -1)
        # Factor the first affine map. Pair costs are independent of entity spelling.
        first, act, last = self.competition
        l = F.linear(context, first.weight[:, : Q + R], first.bias)
        r = F.linear(x.kind, first.weight[:, Q + R :])
        pair = last(act(l[:, :, None] + r[:, None, :])).squeeze(-1).sigmoid()
        same = pair * x.same * x.valid[:, None, :].float()
        old = (same * (i[:, None] > i[None, :]).float()).amax(-1)
        new = (same * (i[:, None] < i[None, :]).float()).amax(-1)
        return torch.cat((context, torch.stack((old, new, x.age / 12, x.impact), -1)), -1)

    def forward(self, x, steps=5):
        context = self.prepare(x)
        focus = x.start
        null = self.null(x.query)
        trace = []
        for _ in range(steps):
            y = self.score(torch.cat((context, focus.unsqueeze(-1)), -1))
            pred = torch.cat((y.masked_fill(~x.valid[:, :, None], -1e4).flatten(1), null), -1)
            trace.append(pred)
            # Only mass spent on continuing advances to a new concept.
            w = (pred * 1.4).softmax(-1)[:, :-1:2]
            focus = (w[:, None] @ x.link).squeeze(1)
        return torch.stack(trace, 1)

    @classmethod
    def load(cls, name="n1_cursor"):
        from .neural_dialogue import restore

        data = restore(name)
        if data["vocabulary"] != EDGES + QUESTIONS:
            raise ValueError("incompatible recurrent reader")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()


def unpack(logits):
    """Decode provenance in read order. Repetition or budget exhaustion never licenses a guess."""
    result = []
    prob, act = logits.softmax(-1).max(-1)
    null = logits.shape[-1] - 1
    for paths, strengths in zip(act.tolist(), prob.tolist(), strict=True):
        chain = []
        confidence = 1.0
        done = False
        for p, strength in zip(paths, strengths, strict=True):
            confidence = min(confidence, strength)
            if p == null or p // 2 in chain:
                break
            chain.append(p // 2)
            if p % 2:
                done = True
                break
        else:
            confidence = 0.0
        result.append((done, tuple(chain), confidence))
    return result
