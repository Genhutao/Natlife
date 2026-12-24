"""Read elliptical requests in the context of a previously selected property."""

import torch
from torch import nn

from .moment import LIMIT, inputs
from .neural_dialogue import restore
from .word_episode import Episode, Query

NAME = "n1_word_axis"
PREV = ("empty", "sound", "count")
WHAT = ("none", "heard", "how_many", "same_sound", "same_count", "again")
WHICH = ("none", "first", "last", "second", "before", "pair", "repeat")
SCHEMA = (PREV, WHAT, WHICH)


class Axis(Episode):
    def __init__(self):
        super().__init__()
        self.answers = nn.Sequential(
            nn.Linear(163, 96), nn.SiLU(), nn.Dropout(0.04), nn.Linear(96, len(WHAT) + len(WHICH))
        )

    @classmethod
    def warm(cls, name):
        old = Episode.load(name)
        m = cls()
        for k in ("emb", "ordinal", "position", "convs", "attention", "out"):
            getattr(m, k).load_state_dict(getattr(old, k).state_dict())
        return m

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("axis schema")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    def forward(self, ids, order, previous):
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        n = pos[:, -1:].clamp_min(1)
        coords = torch.cat([pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()], -1)
        z = (self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid
        z = z.transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(torch.nn.functional.silu(conv(z)))) * mask
        attention = self.attention(z).masked_fill(~mask, -1e4).softmax(-1)
        h = self.out(torch.cat([(attention @ z.transpose(1, 2)).flatten(1), z.amax(2)], 1))
        return self.answers(torch.cat((h, previous * 8), -1)).split((len(WHAT), len(WHICH)), dim=-1)

    @torch.inference_mode()
    def query(self, text, key):
        t = text.strip()
        if not 0 < len(t) <= LIMIT:
            return
        ctx = torch.eye(len(PREV))[PREV.index(key)][None]
        out = self(*inputs([t]), ctx)
        a, b = [v[0].softmax(-1).max(0) for v in out]
        p = min(float(a.values), float(b.values))
        act, i = WHAT[int(a.indices)], WHICH[int(b.indices)]
        if act == "none" or key == "empty" or i == "none" or p < 0.965:
            return
        if act == "again" and i == "repeat":
            return Query("again", "latest", "once", p)
        if act in ("same_sound", "same_count") and i == "pair":
            return Query(act, "pair", "none", p)
        if act in ("heard", "how_many") and i in ("first", "last", "second", "before"):
            return Query(act, "latest" if i == "last" else i, "none", p)
