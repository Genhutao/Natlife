"""Infer what to do with a gesture, a demonstration or an objection.

The only state visible to the language encoder is the current floor,
the availability of distinct kinds of evidence and who is on stage.
A demonstration has a sensory identity but proves no performance.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .moment import LIMIT, inputs
from .neural_dialogue import restore
from .word_episode import Episode

NAME = "n1_word_exchange"
PARENT = "n1_word_episode_subject"
ACTIONS = ("none", "example", "join", "repair", "imitate", "ask", "heard", "how_many")
SOURCES = ("none", "meow", "bark", "quack", "quote", "action", "actor")
TIMES = ("none", "once", "twice", "thrice")
MOOD = ("none", "play", "gentle", "lively")
SCHEMA = (ACTIONS, SOURCES, TIMES, MOOD)
# The two columns for simultaneous evidence differ only in salience.
ORIGINS = ("empty", "quote", "action", "quote_new", "action_new")
CONTEXT = ("quoted", "cat", "has_quote", "has_performance", "latest_quote")


def focus(cat, origin, quoted=False):
    if origin not in ORIGINS:
        raise ValueError(origin)
    return tuple(
        int(x)
        for x in (
            quoted,
            cat,
            origin in ("quote", "quote_new", "action_new"),
            origin in ("action", "quote_new", "action_new"),
            origin in ("quote", "quote_new"),
        )
    )


@dataclass(frozen=True)
class Move:
    action: str
    source: str
    number: str
    feeling: str
    confidence: float


class Exchange(Episode):
    def __init__(self):
        super().__init__()
        self.answers = nn.Sequential(
            nn.Linear(160 + len(CONTEXT), 144),
            nn.SiLU(),
            nn.Dropout(0.055),
            nn.Linear(144, sum(map(len, SCHEMA))),
        )

    @classmethod
    def warm(cls, name=PARENT):
        old = Episode.load(name)
        m = cls()
        for k in ("emb", "ordinal", "position", "convs", "attention", "out"):
            getattr(m, k).load_state_dict(getattr(old, k).state_dict())
        return m

    @classmethod
    def load(cls, name=NAME):
        state = restore(name)
        if state["schema"] != (SCHEMA, CONTEXT):
            raise ValueError("different speech move heads")
        m = cls()
        m.load_state_dict(state["reader"])
        return m.eval()

    def forward(self, ids, order, x):
        valid = ids.ne(0).unsqueeze(-1)
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat([p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()], -1)
        z = ((self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(conv(z)))) * mask
        attn = self.attention(z).masked_fill(~mask, -1e4).softmax(-1)
        h = self.out(torch.cat([(attn @ z.transpose(1, 2)).flatten(1), z.amax(2)], 1))
        return self.answers(torch.cat([h, x * 8], 1)).split(tuple(map(len, SCHEMA)), 1)

    @torch.inference_mode()
    def read(self, text, cat=False, origin="empty", *, quoted=False):
        t = text.strip()
        if not 0 < len(t) <= LIMIT:
            return
        ctx = torch.tensor([focus(cat, origin, quoted)], dtype=torch.float32)
        heads = self(*inputs([t]), ctx)
        p = [z[0].softmax(-1).max(0) for z in heads]
        conf = min(float(z.values) for z in p)
        act, source, num, feel = [label[int(v.indices)] for label, v in zip(SCHEMA, p, strict=True)]
        if conf < 0.967 or act == "none" or (act == "example") != bool(quoted):
            return
        return Move(act, source, num, feel, conf)
