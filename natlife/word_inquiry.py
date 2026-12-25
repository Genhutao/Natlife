"""Question focus in the shared character space of the scene reader.

The question has no access to the last two strings. Its only memory input is
the availability of each channel. Addressing and span extraction are learned.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector
from .word_sharing import LIMIT, inputs

NAME = "n1_word_inquiry"
PARENT = "n1_word_sharing_commit"
FIELDS = (
    ("other", "speech", "food"),
    ("none", "guest", "host", "animal", "third"),
    ("none", "content", "permission", "reported"),
    ("none", "item"),
)
ACCESS = (("missing", "present"),) * 2
RESULT = ("pass", "said_guest", "said_host", "uncertain", "for_guest", "for_host", "for_animal")
VOICE = (RESULT[1:], ("plain", "cat"), VARIANTS)
FORMAT = (FIELDS, ACCESS, RESULT, VOICE)


@dataclass(frozen=True)
class Query:
    topic: str
    actor: str
    relation: str
    reference: str
    effect: str
    start: int
    end: int
    confidence: float


def decision(z, i=0):
    pred = [v[i].softmax(0).max(0) for v in z]
    cols = [c[int(p.indices)] for c, p in zip((*FIELDS, RESULT), pred[:5], strict=True)]
    if cols[-1] == "pass" or cols[0] == "other" or cols[1] in ("none", "third") or cols[2] == "reported":
        return
    conf = min(float(p.values) for p in pred[:5])
    a, b = 0, -1
    if cols[3] == "item":
        a, b = (int(p.indices) for p in pred[-2:])
        conf = min(conf, *(float(p.values) for p in pred[-2:]))
        if b < a or b - a >= 14:
            return
    if conf >= 0.938:
        return Query(*cols, a, b + 1, conf)


def shared(trunk, ids, order):
    valid = ids.ne(0).unsqueeze(-1)
    p = valid.float().cumsum(1)
    n = p[:, -1:].clamp_min(1)
    coords = torch.cat([p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()], -1)
    return (trunk.emb(ids) + trunk.ordinal(order) + trunk.position(coords)) * valid, valid


class Question(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(56, 72)
        self.layers = nn.ModuleList(nn.Conv1d(72, 72, 3, dilation=d, padding=d) for d in (1, 2, 1, 3, 1))
        self.dropout = nn.Dropout(0.065)
        self.attn = nn.Conv1d(72, 6, 1)
        self.bounds = nn.Sequential(nn.Conv1d(72, 56, 3, padding=1), nn.SiLU(), nn.Conv1d(56, 2, 1))
        self.query = nn.Sequential(
            nn.Linear(72 * 7, 142), nn.SiLU(), nn.Dropout(0.06), nn.Linear(142, sum(map(len, FIELDS)))
        )
        self.choose = nn.Sequential(
            nn.Linear(sum(map(len, FIELDS + ACCESS)), 88), nn.SiLU(), nn.Linear(88, len(RESULT))
        )

    def forward(self, features, valid, pointers):
        mask = valid.transpose(1, 2)
        z = (self.proj(features) * valid).transpose(1, 2)
        for layer in self.layers:
            z = (z + self.dropout(F.silu(layer(z)))) * mask
        attention = self.attn(z).masked_fill(~mask, -1e4).softmax(-1)
        h = torch.cat(((attention @ z.transpose(1, 2)).flatten(1), z.amax(-1)), 1)
        fields = self.query(h).split(tuple(map(len, FIELDS)), 1)
        lookup = self.choose(torch.cat([*(v.softmax(1) for v in fields), pointers], 1) * 6)
        bounds = self.bounds(z).masked_fill(~mask, -1e4)
        return *fields, lookup, *bounds.unbind(1)


class Inquiry:
    def __init__(self, net, voice):
        self.net, self.voice = net, voice

    @torch.inference_mode()
    def read(self, base, text, availability):
        if 0 < len(text) <= LIMIT:
            return decision(self.net(*shared(base, *inputs([text])), vector([availability], ACCESS)))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["format"] != FORMAT:
            raise ValueError("inquiry schema")
        net = Question()
        net.load_state_dict(ck["reader"])
        voice = Speller(VOICE, *ck["dictionary"])
        voice.load_state_dict(ck["voice"])
        return cls(net.eval(), voice.eval())
