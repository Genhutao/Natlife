"""Read conversational feedback as a typed observation, an aim and an attribution.

This uses the same token representation and recurrent scene vocabulary as
the joint reader. Prior feedback is one accepted vector, never a transcript.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector
from .word_contrast import LIMIT, Bound, Contrast, inputs

NAME = "n1_word_adjustment"
PARENT = "n1_word_contrast_request"
# axis, whose behaviour, observed magnitude, requested adjustment, speech act
FIELDS = (
    ("none", "speed", "detail"),
    ("none", "agent", "peer", "other"),
    ("unknown", "low", "high"),
    ("none", "down", "up", "keep"),
    (
        "none",
        "objection",
        "request",
        "observe",
        "praise",
        "reason",
        "allow",
        "ask",
        "clarify",
        "dispute",
    ),
)
FORMS = {
    "other": ("none", "none", "unknown", "none", "none"),
    "lag": ("speed", "agent", "low", "up", "objection"),
    "rush": ("speed", "agent", "high", "down", "objection"),
    "quick": ("speed", "agent", "high", "none", "observe"),
    "brisk": ("speed", "agent", "high", "keep", "praise"),
    "patient": ("speed", "agent", "unknown", "none", "allow"),
    "faster": ("speed", "agent", "unknown", "up", "request"),
    "slower": ("speed", "agent", "unknown", "down", "request"),
    "why_lag": ("speed", "agent", "low", "none", "reason"),
    "why_rush": ("speed", "agent", "high", "none", "reason"),
    "own_slow": ("speed", "peer", "low", "none", "observe"),
    "own_fast": ("speed", "peer", "high", "none", "observe"),
    "other_slow": ("speed", "other", "low", "none", "observe"),
    "other_fast": ("speed", "other", "high", "none", "observe"),
    "long": ("detail", "agent", "high", "down", "objection"),
    "thin": ("detail", "agent", "low", "up", "objection"),
    "shorter": ("detail", "agent", "unknown", "down", "request"),
    "fuller": ("detail", "agent", "unknown", "up", "request"),
    "nice": ("detail", "agent", "unknown", "keep", "praise"),
    "what_speed": ("speed", "none", "unknown", "none", "ask"),
    "what_size": ("detail", "none", "unknown", "none", "ask"),
    "positive": ("none", "none", "unknown", "keep", "clarify"),
    "invert": ("none", "none", "unknown", "none", "dispute"),
    "mistaken": ("none", "agent", "unknown", "none", "dispute"),
}
TYPES = tuple(FORMS)
LINKS = ("direct", "prior")
SCHEMA = (TYPES, LINKS, *FIELDS)
STYLES = ("plain", "cat")


@dataclass(frozen=True)
class Reading:
    frame: str
    prior: bool
    confidence: float


def stimulus(rows):
    return vector([FORMS[k] for k in rows], FIELDS)


class Adjust(Bound):
    def __init__(self):
        super().__init__()
        self.answers = nn.Sequential(
            nn.Linear(160 + sum(map(len, FIELDS)), 176),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(176, sum(map(len, SCHEMA))),
        )

    @classmethod
    def warm(cls):
        old = Contrast.load(PARENT).net
        net = cls()
        for k in ("emb", "ordinal", "position", "convs", "relevance", "attention", "out"):
            getattr(net, k).load_state_dict(getattr(old, k).state_dict())
        return net

    def forward(self, ids, order, previous):
        valid = ids.ne(0).unsqueeze(-1)
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat([p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()], -1)
        z = ((self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(F.silu(conv(z)))) * mask
        tag = self.relevance(z)
        prob = tag.softmax(1)
        bias = 2.5 * prob[:, 1:2] - 4.5 * prob[:, 2:3]
        attn = (self.attention(z) + bias).masked_fill(~mask, -1e4).softmax(-1)
        h = self.out(
            torch.cat(((attn @ z.transpose(1, 2)).flatten(1), (z * (1 - 0.7 * prob[:, 2:3])).amax(2)), 1)
        )
        return self.answers(torch.cat((h, previous * 6), 1)).split(tuple(map(len, SCHEMA)), 1)

    @torch.inference_mode()
    def read(self, text, prev="other"):
        if not 0 < len(text) <= LIMIT:
            return
        results = self(*inputs([text]), stimulus([prev]))
        return choose(results, 0, prev)


def choose(results, i, prev):
    votes = [z[i].softmax(-1).max(0) for z in results]
    label, link, *fields = [col[int(p.indices)] for p, col in zip(votes, SCHEMA, strict=True)]
    conf = min(float(p.values) for p in votes[:2])
    if label == "other" or conf < 0.89 or tuple(fields) != FORMS[label]:
        return
    if link == "prior" and prev == "other":
        return
    return Reading(label, link == "prior", conf)


# The voice sees only conceptual properties and provenance. It cannot look up
# a sentence by the input text or by a training-row identifier.
VOICE = (*FIELDS, STYLES, VARIANTS)


class Adjustment:
    def __init__(self, reader, voice):
        self.reader = reader
        self.voice = voice

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["schema"] != (SCHEMA, FORMS, VOICE):
            raise ValueError("adjustment schema")
        net = Adjust()
        net.load_state_dict(d["reader"])
        voice = Speller(VOICE, *d["dictionary"])
        voice.load_state_dict(d["voice"])
        return cls(net.eval(), voice.eval())
