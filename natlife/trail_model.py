"""Use a learned intermediate attention distribution as a query for other memory rows."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .fact_model import LENGTH, OUTCOMES, Facts, Read
from .neural_dialogue import restore


@dataclass(frozen=True)
class PathRead(Read):
    bridge: torch.Tensor


class Trails(Facts):
    def __init__(self, d=64):
        super().__init__(d)
        self.keys = nn.Linear(d, 32)
        self.matching = nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.LayerNorm(d))
        self.word = nn.Linear(d, 3)
        self.summary_link = nn.Sequential(nn.Linear(d * 3, d), nn.SiLU(), nn.Linear(d, d))
        self.infer = nn.Sequential(nn.Linear(d * 2 + 1, d), nn.SiLU(), nn.Linear(d, 1))
        self.project_link = nn.Sequential(nn.Linear(2 * d + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.gate_link = nn.Sequential(nn.Linear(d * 2, 1), nn.Sigmoid())
        nn.init.constant_(self.gate_link[0].bias, -2.5)

    def read(self, m, q, lag, *, ablate=""):
        b, t, w, d = m.key.shape
        h = m.key.flatten(1, 2)
        token = m.tokens.flatten(1, 2)
        exact = token[:, :, None].eq(q.tokens[:, None]).float()
        if ablate in ("link", "concept"):
            exact = exact * 0
        a = (self.keys(h) @ self.keys(q.key).transpose(1, 2)) * 32**-0.5
        a = (a + 3 * exact).masked_fill(~q.valid[:, None], -10000.0).softmax(-1)
        shared = (a * exact).sum(-1, keepdim=True)
        item = self.matching(torch.cat((h, a @ q.key, shared), -1))
        weights = self.word(item).reshape(b, t, w, 3).masked_fill(~m.valid[:, :, :, None], -10000.0)
        pooled = weights.transpose(2, 3).softmax(-1) @ item.reshape(b, t, w, d)
        fact = self.summary_link(pooled.flatten(2))[:, :, None, :].expand(-1, -1, w, -1).flatten(1, 2)
        delay = 1 / (1 + lag.float()) if ablate != "focus" else lag.float() * 0
        via = self.infer(
            torch.cat((item, fact, delay[:, :, None, None].expand(-1, -1, w, 1).flatten(1, 2)), -1)
        )
        via = via.squeeze(-1).masked_fill(~m.valid.flatten(1, 2), -10000.0)
        # At most 12 active intermediate symbols. Cost is linear in stored positions.
        n = min(12, t * w)
        score, index = via.topk(n)
        mass = score.softmax(-1)
        symbols = token.gather(1, index)
        ids = torch.arange(t, device=h.device)[None, :, None].expand(b, t, w).reshape(b, -1)
        remote = (ids[:, :, None] != ids.gather(1, index)[:, None, :]).float()
        linked = remote * mass[:, None, :]
        edge = token[:, :, None].eq(symbols[:, None, :]).float() * linked
        if ablate in ("link", "concept"):
            edge = edge * 0
        keys = h.gather(1, index[:, :, None].expand(-1, -1, d))
        value = linked @ keys
        strength = edge.sum(-1, keepdim=True)
        nearby = strength.reshape(b, t, w, 1).sum(2, keepdim=True).expand(-1, -1, w, -1).flatten(1, 2)
        delta = self.project_link(torch.cat((item, value, strength, nearby), -1))
        update = self.gate_link(torch.cat((item, fact), -1)) * delta
        if ablate in ("bridge", "concept", "association"):
            update = update * 0
        base = super().read(replace(m, key=(h + update).reshape(b, t, w, d)), q, lag, ablate=ablate)
        return PathRead(**vars(base), bridge=via)


def path_loss(out, x, rows):
    # Auxiliary supervision applies only on exercises with an annotated intermediary.
    labels = torch.zeros_like(x, dtype=torch.float32)
    for i, row in enumerate(rows):
        turn, left, right = row.via
        labels[i, turn, 1 + left : 1 + right] = 1.0 / (right - left)
    return F.cross_entropy(out.bridge, labels.flatten(1))


def load_trails(name="n1_trails"):
    state = restore(name)
    if state["outcomes"] != OUTCOMES or state["length"] != LENGTH:
        raise ValueError("unexpected reader")
    net = Trails(state["d"])
    net.load_state_dict(state["model"])
    return net.eval()
