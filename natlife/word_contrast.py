"""Learn the scope of an objection together with the selected event.

The learner sees all characters in the current event at once. A tagger
biases the pooling of the shared reader before the action, participant
and topic heads. Earlier words are never deleted or rewritten.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .role_goal_plan import Speller, vector
from .word_gesture import (
    ACT,
    CONTEXT,
    KIND,
    LIMIT,
    SPEECH,
    WHO,
    Gesture,
    Link,
    Reader,
    inputs,
)

SCHEMA = (ACT + ("listen",), KIND, WHO)
WORDS = (SPEECH[0] + ("listen",), SPEECH[1])
TAGS = ("neutral", "retained", "dismissed")
NAME = "n1_word_contrast"
PARENT = "n1_word_gesture_v3"


@dataclass(frozen=True)
class Reading(Link):
    focus: tuple = ()


class Bound(Reader):
    def __init__(self):
        super().__init__()
        self.answers[-1] = nn.Linear(146, sum(map(len, SCHEMA)))
        self.relevance = nn.Sequential(nn.Conv1d(56, 56, 5, padding=2), nn.SiLU(), nn.Conv1d(56, 3, 1))

    @classmethod
    def warm(cls):
        old = Gesture.load(PARENT).net
        m = cls()
        for part in ("emb", "ordinal", "position", "convs", "attention", "out"):
            getattr(m, part).load_state_dict(getattr(old, part).state_dict())
        m.answers[0].load_state_dict(old.answers[0].state_dict())
        with torch.no_grad():
            for a, b in zip(m.answers[-1].parameters(), old.answers[-1].parameters(), strict=True):
                a[: len(ACT)].copy_(b[: len(ACT)])
                a[len(ACT) + 1 :].copy_(b[len(ACT) :])
            m.answers[-1].bias[len(ACT)] = -1
            m.relevance[-1].bias[0] = 2.0
        return m

    def forward(self, ids, order, context):
        valid = ids.ne(0).unsqueeze(-1)
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat((p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()), -1)
        z = ((self.emb(ids) + self.ordinal(order) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.dropout(F.silu(conv(z)))) * mask
        tags = self.relevance(z)
        prob = tags.softmax(1)
        # Suppress the competing clause, keeping a residual for compositional
        # meaning ("don't comfort *me*, let me comfort *you*").
        bias = 3.5 * prob[:, 1:2] - 7 * prob[:, 2:3]
        attn = (self.attention(z) + bias).masked_fill(~mask, -1e4).softmax(-1)
        pooled = (z * (1 - 0.85 * prob[:, 2:3])).amax(2)
        h = self.out(torch.cat(((attn @ z.transpose(1, 2)).flatten(1), pooled), 1))
        out = self.answers(torch.cat((h, context * 7), 1))
        return (*out.split(tuple(map(len, SCHEMA)), 1), tags.transpose(1, 2))

    @torch.inference_mode()
    def link(self, text, context):
        if not 0 < len(text) <= LIMIT:
            return
        *out, tags = self(*inputs([text]), vector([context], CONTEXT))
        scores = [v[0].softmax(-1).max(0) for v in out]
        act, kind, owner = [col[int(t.indices)] for col, t in zip(SCHEMA, scores, strict=True)]
        confidence = min(float(t.values) for t in scores)
        if act == "other" or confidence < 0.968:
            return
        focus = tuple(tags[0].argmax(-1).tolist())
        if 1 not in focus or 2 not in focus:
            focus = ()
        return Reading(act, kind, owner, confidence, focus)


class Contrast(Gesture):
    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["format"] != (SCHEMA, CONTEXT, WORDS, TAGS):
            raise ValueError("event schema")
        net = Bound()
        net.load_state_dict(d["net"])
        voice = Speller(WORDS, *d["dictionary"])
        voice.load_state_dict(d["voice"])
        return cls(net.eval(), voice.eval())
