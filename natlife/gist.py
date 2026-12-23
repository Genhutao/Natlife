"""Rank scarce verbal attention among the latest delivered concept traces.

No strings, token ids, or dialogue-specific feature columns enter this model.
Two heads estimate importance and overlap. One topic can have many witnesses.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .joint_voice import TOPICS
from .neural_dialogue import restore

NAME = "n1_gist"
SIZE = 14
ATTRS = ("freshness", "strength", "mood", "repair")


class Gist(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys = nn.Sequential(nn.Linear(len(TOPICS), 32), nn.SiLU(), nn.Linear(32, 24))
        self.attend = nn.Sequential(nn.Linear(24 + len(ATTRS) + 3, 56), nn.SiLU(), nn.Linear(56, 1))

    def forward(self, identity, feat, shared, live):
        z = self.keys(identity)
        overlap = z @ z.transpose(1, 2)
        prob = overlap.sigmoid()
        associated = prob * live.unsqueeze(1)
        linked = torch.stack(
            (
                associated.sum(2) / SIZE,
                (associated * feat[:, :, 0].unsqueeze(1)).amax(2),
                shared.amax(2),
            ),
            dim=2,
        )
        score = self.attend(torch.cat((z, feat, linked), dim=-1)).squeeze(-1)
        return score.masked_fill(live < 0.5, -1e3), overlap

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != (TOPICS, SIZE, ATTRS):
            raise ValueError("incompatible evidence")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def select(self, items, turn):
        if not items:
            return ()
        if len(items) > SIZE:
            raise ValueError("oversized focus")
        ids = F.one_hot(torch.tensor([[TOPICS.index(a.topic) for a in items]]), len(TOPICS)).float()
        feat = torch.tensor(
            [
                [
                    [
                        max(0.0, 1.0 - (turn - a.turn) / SIZE),
                        float(a.strength),
                        float(a.mood != "neutral"),
                        float(a.amended),
                    ]
                    for a in items
                ]
            ]
        )
        shared = torch.tensor(
            [
                [
                    [
                        float(i != j and bool(set(a.witnesses) & set(b.witnesses)))
                        for j, b in enumerate(items)
                    ]
                    for i, a in enumerate(items)
                ]
            ]
        )
        score, overlap = self(ids, feat, shared, torch.ones(1, len(items)))
        selected = []
        for i in score[0].argsort(descending=True).tolist():
            if any(float(overlap[0, i, j]) > 0 for j in selected):
                continue
            selected.append(i)
            if len(selected) == 3:
                break
        return tuple(items[i] for i in sorted(selected))
