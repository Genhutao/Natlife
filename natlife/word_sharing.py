"""Read an offer, an intention or a report together with its scene referent.

One current event, the source channel, short lived focus and a phase. The
reply channel is read only after delivery. Exact character values bypass the
embedding hash through learned boundaries. No lists of foods at inference.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector
from .word_adjustment import LIMIT, Adjust, inputs

NAME = "n1_word_sharing"
PHASE = ("empty", "mentioned", "offered", "taken", "declined", "given")
STATE = (("incoming", "delivered"), PHASE, ("none", "dormant", "focus"))
# What was expressed, who would eat, source, attitude, act of the speaker.
ACTS = ("other", "mention", "ask", "protest", "receive", "decline", "give", "name", "history", "lack")
PARTIES = ("none", "guest", "host")
SOURCE = ("none", "span", "prior", "unknown")
AFFECT = ("ordinary", "upset")
OUT = (
    "pass",
    "notice",
    "offer",
    "again",
    "mend",
    "remind",
    "soothe",
    "accept",
    "stop",
    "enjoy",
    "identify",
    "prepared",
    "received",
    "withdrawn",
    "gift",
    "unshared",
    "which",
    "missing",
    "missing_upset",
)
HEADS = (ACTS, PARTIES, SOURCE, AFFECT, OUT, PHASE)
VOICE = (OUT[2:], ("plain", "cat", "story"), VARIANTS)
FORMAT = (STATE, HEADS, VOICE)
SLOT = "¤"


@dataclass(frozen=True)
class Turn:
    act: str
    party: str
    source: str
    affect: str
    effect: str
    phase: str
    start: int
    end: int
    confidence: float


def interpret(z, i=0):
    votes = [k[i].softmax(-1).max(0) for k in z]
    fields = [col[int(x.indices)] for col, x in zip(HEADS, votes[:6], strict=True)]
    if fields[0] == "other":
        return
    p = min(float(q.values) for q in votes[:6])
    a, b = (int(k.indices) for k in votes[-2:])
    if fields[2] == "span":
        p = min(p, *(float(q.values) for q in votes[-2:]))
        if a > b or b - a >= 14:
            return
    else:
        a, b = 0, -1
    if p < 0.895:
        return
    return Turn(*fields, a, b + 1, p)


class Share(Adjust):
    def __init__(self):
        super().__init__()
        self.locate = nn.Sequential(nn.Conv1d(56, 64, 3, padding=1), nn.SiLU(), nn.Conv1d(64, 2, 1))
        self.answers = nn.Sequential(
            nn.Linear(160 + sum(map(len, STATE)), 192),
            nn.SiLU(),
            nn.Dropout(0.065),
            nn.Linear(192, sum(map(len, HEADS[:4]))),
        )
        self.outcome = nn.Sequential(
            nn.Linear(sum(map(len, HEADS[:4] + STATE)), 128),
            nn.SiLU(),
            nn.Linear(128, sum(map(len, HEADS[4:]))),
        )

    def forward(self, ids, order, context):
        valid = ids.ne(0).unsqueeze(-1)
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat([p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()], -1)
        z = ((self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(F.silu(conv(z)))) * mask
        prob = self.relevance(z).softmax(1)
        bias = 2.5 * prob[:, 1:2] - 4.5 * prob[:, 2:3]
        attn = (self.attention(z) + bias).masked_fill(~mask, -1e4).softmax(-1)
        h = self.out(
            torch.cat(((attn @ z.transpose(1, 2)).flatten(1), (z * (1 - 0.7 * prob[:, 2:3])).amax(2)), 1)
        )
        bounds = self.locate(z).masked_fill(~mask, -1e4)
        meaning = self.answers(torch.cat((h, context * 7), 1)).split(tuple(map(len, HEADS[:4])), 1)
        # Only learned factors and a concept state may drive the transition.
        x = torch.cat([*(f.softmax(1) for f in meaning), context], 1)
        result = self.outcome(x * 7).split(tuple(map(len, HEADS[4:])), 1)
        return *meaning, *result, *bounds.unbind(1)

    @torch.inference_mode()
    def read(self, text, state):
        if 0 < len(text) <= LIMIT:
            return interpret(self(*inputs([text]), vector([state], STATE)))


class Sharing:
    def __init__(self, reader, voice):
        self.reader = reader
        self.voice = voice

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["format"] != FORMAT:
            raise ValueError("sharing schema")
        net = Share()
        net.load_state_dict(d["reader"])
        voice = Speller(VOICE, *d["dictionary"])
        voice.load_state_dict(d["voice"])
        return cls(net.eval(), voice.eval())
