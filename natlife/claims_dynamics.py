"""A learned temporal read on a bounded, typed evidence set.

Inhibition is directional. The matrix never lets an old claim erase a later
correction. The network learns which kinds of new evidence displace earlier
rows and which preserve alternatives. Values are anonymous equality classes.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .claims import STORED
from .neural_dialogue import restore

MODES = (*STORED, "belief")
VIEWS = (
    "inactive",
    "attributed",
    "established",
    "hypothetical",
    "hearsay",
    "speculative",
    "negative",
    "withdrawn",
    "believed",
)
N = len(MODES)


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(N * 2 + 1, 32), nn.SiLU(), nn.Linear(32, 16), nn.Tanh())
        self.read = nn.Sequential(nn.Linear(N + 16, 32), nn.SiLU(), nn.Linear(32, len(VIEWS)))

    def forward(self, mode, identical, later):
        n = mode.size(1)
        pair = torch.cat(
            (
                mode[:, :, None, :].expand(-1, -1, n, -1),
                mode[:, None, :, :].expand(-1, n, -1, -1),
                identical.unsqueeze(-1),
            ),
            -1,
        )
        z = self.pair(pair)
        suppress = (z * later.unsqueeze(-1)).amax(2)
        return self.read(torch.cat((mode, suppress), -1))

    @classmethod
    def load(cls, name="n1_commitments"):
        data = restore(name)
        if data["schema"] != (MODES, VIEWS):
            raise ValueError("invalid type system")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()


def signals(kinds, values):
    t = torch.arange(kinds.size(1))
    after = (t[None, None, :] > t[None, :, None]).expand(len(kinds), -1, -1)
    return F.one_hot(kinds, N).float(), values[:, :, None].eq(values[:, None, :]).float(), after.float()


@dataclass(frozen=True)
class Evidence:
    # owner = (person code, surface entity), normalized attribute name
    key: tuple
    value: str
    mode: str
    turn: int
    day: int
    speaker: str = ""
    chain: tuple = ()
    antecedents: tuple = ()
    observer: str = ""

    def refs(self):
        return tuple(dict.fromkeys((*self.antecedents, self.turn)))


@dataclass(frozen=True)
class Judgment:
    record: Evidence
    status: str
    strength: float


@torch.inference_mode()
def judge(net, records):
    if not records:
        return ()
    if len({r.key for r in records}) != 1:
        raise ValueError("unrelated keys in one claim set")
    if any(a.turn > b.turn for a, b in zip(records, records[1:])):
        raise ValueError("out of order commitments")
    values = {}
    ids = [values.setdefault(r.value, len(values)) for r in records]
    modes = [MODES.index(s.mode) for s in records]
    x = signals(torch.tensor([modes]), torch.tensor([ids]))
    conf, y = net(*x)[0].softmax(-1).max(-1)
    return tuple(Judgment(r, VIEWS[int(c)], float(p)) for r, c, p in zip(records, y, conf, strict=True))
