"""Content-addressed selection of coexisting views of the same object.

Every row has an ephemeral address and a role. The selection head operates on
an unordered set after directional suppression. No answer string, person
identity, label-specific bias by topic, or absolute position enters the head.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .claims_dynamics import VIEWS
from .neural_dialogue import restore
from .place_view import ACTIONS

FLAGS = ("same_object", "same_holder_or_unbound", "holder", "chain", "observer")
OUTPUT = ("ignored", "direct", "mind", "via", "unconfirmed", "possible", "negative", "witness")
SCHEMA = (ACTIONS, VIEWS, FLAGS, OUTPUT)


class Attach(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(sum(map(len, SCHEMA[:-1])), 80),
            nn.SiLU(),
            nn.Linear(80, 48),
            nn.SiLU(),
            nn.Linear(48, len(OUTPUT)),
        )

    def forward(self, x):
        return self.score(x)

    @classmethod
    def load(cls, name="n1_evidence_role"):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("wrong role schema")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def select(self, rows, event, key, without=""):
        result = {k: [] for k in OUTPUT}
        if not rows:
            return result
        flags = torch.tensor(
            [
                [
                    r.record.key == key,
                    not event.person or r.record.speaker == event.person,
                    bool(r.record.speaker),
                    bool(r.record.chain),
                    bool(r.record.observer),
                ]
                for r in rows
            ]
        )
        op = torch.full((len(rows),), ACTIONS.index(event.act))
        status = torch.tensor([VIEWS.index(x.status) for x in rows])
        feats = features(op, status, flags)
        if without == "status":
            feats[..., len(ACTIONS) : len(ACTIONS) + len(VIEWS)] = 0
        if without == "intent":
            feats[..., : len(ACTIONS)] = 0
        probability, role = self(feats).softmax(-1).max(-1)
        for scored, p, y in zip(rows, probability, role, strict=True):
            if p >= 0.78:
                result[OUTPUT[int(y)]].append(scored.record)
        return result


def features(op, status, flags):
    return torch.cat((F.one_hot(op, len(ACTIONS)), F.one_hot(status, len(VIEWS)), flags), -1).float()
