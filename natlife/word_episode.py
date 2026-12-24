"""Re-read compact performed events. One attention reader for query and focus.

Speech and amount are independent from the decision to replay. Current
context contains only two bits of evidence (a live voice, a live task).
The runtime binds the resulting reference to existing, dated witnesses.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .moment import LIMIT, Moment, inputs
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller
from .word_focus import Focus

NAME = "n1_word_episode"
PARENT = "n1_word_carry"
OPS = (
    "none",
    "again",
    "same_sound",
    "same_count",
    "heard",
    "how_many",
    "operands",
    "prior_task",
    "tasks",
    "withhold",
)
TIMES = ("none", "latest", "first", "pair", "previous")
NUMBERS = ("none", "once", "twice", "thrice")
SCHEMA = (OPS, TIMES, NUMBERS)


def target(k, s, t):
    if k in ("again", "more_two", "more_three") and s:
        return ("again", "latest", {"again": "once", "more_two": "twice", "more_three": "thrice"}[k])
    if k in ("same_sound", "same_count"):
        return (k, "pair", "none")
    if k in ("heard", "how_many"):
        return (k, "latest", "none")
    if k in ("first_sound", "first_count"):
        return ("heard" if k == "first_sound" else "how_many", "first", "none")
    if k in ("operands", "prior_task", "tasks", "withhold") and t:
        return (k, {"prior_task": "previous", "tasks": "pair"}.get(k, "latest"), "none")
    return ("none", "none", "none")


PHRASES = (
    (
        "meow",
        "quack",
        "bark",
        "once",
        "twice",
        "thrice",
        "same",
        "different",
        "number_pair",
        "single_number",
        "prior_task",
        "tasks",
        "withhold",
        "first",
        "latest",
        "how_many",
        "missing",
        "single",
        "unknown_task",
        "clear",
    ),
    VARIANTS,
)


@dataclass(frozen=True)
class Query:
    op: str
    time: str
    number: str
    confidence: float


class Episode(Moment):
    def __init__(self):
        super().__init__()
        self.out = nn.Sequential(nn.Linear(56 * 7, 160), nn.SiLU(), nn.Dropout(0.08))
        self.answers = nn.Sequential(
            nn.Linear(162, 112), nn.SiLU(), nn.Linear(112, sum(map(len, SCHEMA)))
        )

    @classmethod
    def warm(cls):
        old = Focus.load(PARENT)
        m = cls()
        for k in ("emb", "ordinal", "position", "convs", "attention"):
            getattr(m, k).load_state_dict(getattr(old, k).state_dict())
        m.out.load_state_dict(old.readout.state_dict())
        return m

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["episode"] != SCHEMA:
            raise ValueError("incompatible episodes")
        m = cls()
        m.load_state_dict(d["reader"])
        return m.eval()

    def forward(self, ids, order, observed):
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
        return self.answers(torch.cat((h, observed * 7), -1)).split(tuple(map(len, SCHEMA)), 1)

    @torch.inference_mode()
    def read(self, text, sound, task):
        text = text.strip()
        if not 0 < len(text) <= LIMIT:
            return
        result = self(*inputs([text]), torch.tensor([[sound, task]], dtype=torch.float32))
        p = [x[0].softmax(-1).max(0) for x in result]
        op, t, n = [tags[int(v.indices)] for tags, v in zip(SCHEMA, p, strict=True)]
        conf = min(float(v.values) for v in p)
        if op != "none" and conf >= 0.95:
            return Query(op, t, n, conf)


class Voice(Speller):
    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["phrases"] != PHRASES:
            raise ValueError("voice")
        m = cls(PHRASES, *d["dictionary"])
        m.load_state_dict(d["voice"])
        return m.eval()

    def line(self, key, var, *values):
        result = self.spell((key, VARIANTS[var % len(VARIANTS)]))
        if (
            not result
            or (result.count("X"), result.count("Y")) != (int(bool(values)), int(len(values) > 1))
            or len(values) > 2
            or not all(values)
        ):
            return
        for tag, v in zip("XY", values):
            result = result.replace(tag, v)
        return result
