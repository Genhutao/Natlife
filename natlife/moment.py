"""Learn which version and which property of a short-lived episode a question refers to.

Current text only. The question never receives old utterances or a list of
candidate values. The two retrieval axes share a character representation.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .expression import LIMIT, encode
from .joint_turn import JointTurn
from .neural_dialogue import restore

NAME = "n1_moment"
PARENT = "n1_joint_register"
TIMES = ("none", "first", "previous", "latest", "compare")
FIELDS = ("none", "formula", "value", "regard", "follow")
SCHEMA = (TIMES, FIELDS)
ORDINAL = "一二三四五六七八九十壹贰两1234567890"


def inputs(texts):
    words = encode(texts)
    width = words.shape[1]
    ordinal = torch.tensor([[ORDINAL.find(c) + 1 for c in t] + [0] * (width - len(t)) for t in texts])
    return words, ordinal


@dataclass(frozen=True)
class Question:
    when: str
    field: str
    confidence: float


class Moment(nn.Module):
    def __init__(self):
        super().__init__()
        parent = JointTurn()
        self.emb = parent.emb
        self.convs = parent.convs
        self.dropout = parent.drop
        self.ordinal = nn.Embedding(len(ORDINAL) + 1, 56, padding_idx=0)
        self.position = nn.Linear(4, 56, bias=False)
        self.attention = nn.Conv1d(56, 6, 1)
        self.out = nn.Sequential(
            nn.Linear(56 * 7, 168), nn.SiLU(), nn.Dropout(0.085), nn.Linear(168, sum(map(len, SCHEMA)))
        )

    @classmethod
    @torch.no_grad()
    def warm(cls):
        model = cls()
        parent = JointTurn.load(PARENT)
        model.emb.load_state_dict(parent.emb.state_dict())
        model.convs.load_state_dict(parent.convs.state_dict())
        model.attention.weight[:4].copy_(parent.attention.weight)
        model.attention.bias[:4].copy_(parent.attention.bias)
        model.ordinal.weight.mul_(0.03)
        model.position.weight.mul_(0.03)
        return model

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible temporal labels")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    def forward(self, ids, order):
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        n = pos[:, -1:].clamp_min(1)
        coords = torch.cat([pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()], -1)
        z = (self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid
        z = z.transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(conv(z)))) * mask
        attn = self.attention(z).masked_fill(~mask, -1e4).softmax(-1)
        v = torch.cat([(attn @ z.transpose(1, 2)).flatten(1), z.amax(2)], 1)
        return self.out(v).split(tuple(map(len, SCHEMA)), 1)

    @torch.inference_mode()
    def read(self, text):
        if not text or not 0 < len(text.strip()) <= LIMIT:
            return
        pairs = [x[0].softmax(-1).max(0) for x in self(*inputs([text.strip()]))]
        t, k = [v[int(x.indices)] for v, x in zip(SCHEMA, pairs, strict=True)]
        confidence = min(float(x.values) for x in pairs)
        if t == "none" or k == "none" or confidence < 0.965:
            return
        return Question(t, k, confidence)
