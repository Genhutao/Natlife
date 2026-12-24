"""Joint turn direction, contact type, role and short-memory perspective."""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller
from .word_exchange import LIMIT, Exchange, inputs
from .word_exchange import NAME as PARENT

NAME = "n1_word_gesture"
KIND = ("none", "touch", "hug", "comfort", "praise", "toy")
WHO = ("none", "user", "actor")
ACT = ("other", "act", "stop", "recall", "same", "reverse", "refocus")
RECENT = ("none", "user", "actor")
SCHEMA = (ACT, KIND, WHO)
CONTEXT = (KIND, RECENT, ("ordinary", "cat"))
MOVES = ("touch", "hug", "comfort", "praise", "toy")
SPEECH = (
    tuple(
        f"{op}_{k}_{who}"
        for op in ("do", "recall")
        for k in MOVES
        for who in WHO[1:]
        if k != "toy" or who == "user"
    )
    + ("stop", "unknown", "need"),
    VARIANTS,
)


@dataclass(frozen=True)
class Link:
    act: str
    kind: str
    speaker: str
    confidence: float


class Reader(Exchange):
    def __init__(self):
        super().__init__()
        self.answers = nn.Sequential(
            nn.Linear(160 + sum(map(len, CONTEXT)), 146),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(146, sum(map(len, SCHEMA))),
        )

    @classmethod
    def warm(cls):
        parent = Exchange.load(PARENT)
        m = cls()
        for key in ("emb", "ordinal", "position", "convs", "attention", "out"):
            getattr(m, key).load_state_dict(getattr(parent, key).state_dict())
        return m

    def forward(self, ids, order, context):
        valid = ids.ne(0).unsqueeze(-1)
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat((p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()), -1)
        z = ((self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(conv(z)))) * mask
        attn = self.attention(z).masked_fill(~mask, -1e4).softmax(-1)
        h = self.out(torch.cat(((attn @ z.transpose(1, 2)).flatten(1), z.amax(2)), 1))
        return self.answers(torch.cat((h, context * 7), 1)).split(tuple(map(len, SCHEMA)), 1)

    @torch.inference_mode()
    def link(self, text, context):
        from .role_goal_plan import vector

        if not 0 < len(text) <= LIMIT:
            return
        z = self(*inputs([text]), vector([context], CONTEXT))
        p = [v[0].softmax(-1).max(0) for v in z]
        y = [k[int(s.indices)] for k, s in zip(SCHEMA, p, strict=True)]
        conf = min(float(t.values) for t in p)
        if y[0] == "other" or conf < 0.968:
            return
        return Link(*y, conf)


class Gesture:
    def __init__(self, net, voice):
        self.net = net
        self.voice = voice

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["format"] != (SCHEMA, CONTEXT, SPEECH):
            raise ValueError("gesture schema")
        net = Reader()
        net.load_state_dict(d["net"])
        voice = Speller(SPEECH, *d["dictionary"])
        voice.load_state_dict(d["voice"])
        return cls(net.eval(), voice.eval())
