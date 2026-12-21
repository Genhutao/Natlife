"""Answer by binding the query to episodes before comparing their order and following links."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from .fact_model import LENGTH, OUTCOMES
from .neural_dialogue import restore
from .trail_model import PathRead, Trails


@dataclass(frozen=True)
class BoundRead(PathRead):
    address: torch.Tensor


class AnchorReader(Trails):
    def __init__(self, d=64):
        super().__init__(d)
        self.salient_key = nn.Linear(d, 32)
        self.bind = nn.Sequential(nn.Linear(d * 2 + 4, d), nn.SiLU(), nn.LayerNorm(d))
        self.salient_word = nn.Linear(d, 3)
        self.location = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, 1))
        self.relative = nn.Sequential(nn.Linear(d + 6, d), nn.SiLU(), nn.Linear(d, d))
        self.change = nn.Linear(d, 1)
        nn.init.constant_(self.change.bias, -2.8)

    def condition(self, m, q, lag, ablate=""):
        b, t, w, d = m.key.shape
        h = m.key.flatten(1, 2)
        token = m.tokens.flatten(1, 2)
        exact = token[:, :, None].eq(q.tokens[:, None, :]).float()
        exact = exact * m.valid.flatten(1, 2)[:, :, None].float() * q.valid[:, None, :].float()
        if ablate in ("link", "concept"):
            exact = exact * 0
        occurrences = exact.sum(1, keepdim=True)
        # The same character repeated in every message carries little address information.
        rare = (exact / occurrences.clamp_min(1)).sum(-1, keepdim=True)
        rel = (self.salient_key(h) @ self.salient_key(q.key).transpose(1, 2)) * 32**-0.5
        align = (rel + exact * 3.0).masked_fill(~q.valid[:, None, :], -1e4).softmax(-1)
        affinity = (align * exact).sum(-1, keepdim=True)
        local = rare.reshape(b, t, w, 1).sum(2, keepdim=True).expand(-1, -1, w, -1).flatten(1, 2)
        priority = m.priority.flatten(1, 2)[:, :, None].sigmoid()
        features = torch.cat((h, align @ q.key, rare, affinity, local, priority), -1)
        matched = self.bind(features).reshape(b, t, w, d)
        pool = self.salient_word(matched).masked_fill(~m.valid[:, :, :, None], -1e4)
        summary = (pool.transpose(2, 3).softmax(-1) @ matched).flatten(2)
        match = self.location(summary).squeeze(-1).masked_fill(~m.valid.any(-1), -1e4)
        prob = match.sigmoid()
        # Compare against other *relevant* episodes rather than just the clock.
        delay = lag.float()
        prior = delay[:, None, :] > delay[:, :, None]
        before = (prior.float() @ prob[:, :, None]).squeeze(-1)
        after = (prior.transpose(1, 2).float() @ prob[:, :, None]).squeeze(-1)
        if ablate == "focus":
            before = before * 0
            after = after * 0
        rank = torch.stack(
            (
                prob,
                1 / (1 + before),
                1 / (1 + after),
                before / (1 + before + after),
                after / (1 + before + after),
                prob / (1 + before + after),
            ),
            -1,
        )
        spread = rank[:, :, None, :].expand(-1, -1, w, -1)
        update = self.relative(torch.cat((matched, spread), -1)) * self.change(matched).sigmoid()
        if ablate in ("concept", "address"):
            update = update * 0
        return replace(m, key=m.key + update), match

    def read(self, m, q, lag, *, ablate=""):
        adjusted, match = self.condition(m, q, lag, ablate)
        out = super().read(adjusted, q, lag, ablate=ablate)
        return BoundRead(**vars(out), address=match)


def load_anchor(name="n1_anchor"):
    ck = restore(name)
    if ck["length"] != LENGTH or ck["outcomes"] != OUTCOMES:
        raise ValueError("incompatible anchor model")
    net = AnchorReader(ck["d"])
    net.load_state_dict(ck["model"])
    return net.eval()
