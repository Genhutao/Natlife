"""Read an evaluation of *how* an action was handled, independently of its outcome.

The stance, subject of the evaluation and temporal scope are supervised
separately. No evaluation is itself a command to run the pending action.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .expression import LIMIT, encode
from .joint_turn import JointTurn
from .neural_dialogue import restore

PARENT = "n1_joint_identity"
NAME = "n1_interaction_read"
SCOPES = ("other", "preference", "review", "correct", "withdraw", "query", "temporary")
KINDS = ("none", "play", "direct", "this")
POLARITY = ("none", "like", "dislike")
SCHEMA = (SCOPES, KINDS, POLARITY)
SIZES = tuple(map(len, SCHEMA))


@dataclass(frozen=True)
class Evaluation:
    scope: str
    kind: str
    feeling: str
    score: float

    def valid(self):
        if self.scope in ("preference", "correct", "review"):
            return (
                self.kind in ("play", "direct") or self.kind == "this" and self.scope == "review"
            ) and self.feeling in ("like", "dislike")
        if self.scope == "temporary":
            return self.kind in ("play", "direct") and self.feeling in ("like", "dislike")
        return self.kind == "none" and self.feeling == "none"


class Assessment(nn.Module):
    def __init__(self):
        super().__init__()
        root = JointTurn()
        self.emb = root.emb
        self.convs = root.convs
        self.attention = root.attention
        self.dropout = nn.Dropout(0.08)
        self.label = nn.Sequential(
            nn.Linear(56 * 5, 144), nn.SiLU(), nn.Dropout(0.08), nn.Linear(144, sum(SIZES))
        )

    def forward(self, x):
        valid = x.ne(0).unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(layer(z)))) * valid
        weights = self.attention(z).masked_fill(~valid, -1e4).softmax(-1)
        features = torch.cat(
            ((weights @ z.transpose(1, 2)).flatten(1), z.masked_fill(~valid, -1e4).amax(2)), dim=1
        )
        return self.label(features).split(SIZES, dim=1)

    @classmethod
    def expand(cls):
        parent = JointTurn.load(PARENT)
        m = cls()
        weights = {
            k: v
            for k, v in parent.state_dict().items()
            if k.startswith(("emb.", "convs.", "attention."))
        }
        m.load_state_dict(weights, strict=False)
        return m

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("feedback inventory")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()

    @torch.inference_mode()
    def read(self, text):
        if not text or len(text) > LIMIT:
            return Evaluation("other", "none", "none", 0.0)
        fields = [v[0].softmax(0).max(0) for v in self(encode([text]))]
        values = [keys[int(t.indices)] for keys, t in zip(SCHEMA, fields, strict=True)]
        return Evaluation(*values, min(float(t.values) for t in fields))
