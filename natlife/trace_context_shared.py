"""One shared encoder for current observations, episodic questions and habits.

An input reaches the text encoder once. It predicts an utterance act, the target
of a query, calendar, time of day, weather, five typed spans and span presence.
Profile data and the identity of the correct answer are never encoder inputs.
This is an offline candidate, not attached to the default web path.
"""

import torch
from torch import nn

from .neural_dialogue import restore
from .occasion_model import DAYS, PERIODS, WEATHER, WORDS, Reading
from .occasion_verify_model import LIMIT, Verifier, encode
from .trace_context_reader import TARGETS, ContextReader

PARENT = "n1_trace_context_a"
NAME = "n1_trace_context_shared"
ACTIONS = ("defer", "query", "habit", "record")
LABELS = (ACTIONS, TARGETS, DAYS, PERIODS, WEATHER)
SCHEMA = ("single-utterance-admission-1", *LABELS, WORDS)


class SharedReader(ContextReader):
    def __init__(self, seed):
        super().__init__(Verifier())
        for role in ("embed", "stem", "layers", "attend", "reduce", "context", "local"):
            setattr(self, role, getattr(seed, role))
        self.frame = nn.Linear(self.reduce[0].out_features, sum(map(len, LABELS)) + len(WORDS))
        self.tag = nn.Linear(self.context.out_features, len(WORDS) + 1)
        with torch.no_grad():
            # Preserve the initial question and date features. New utterance
            # act, independent presence bits and other spans are still learned.
            for dst, source in (
                (self.frame.weight, seed.frame.weight),
                (self.frame.bias, seed.frame.bias),
            ):
                dst[:3].copy_(source[:3])
                dst[4 : -len(WORDS)].copy_(source[3:-8])
            for dst, source in ((self.tag.weight, seed.tag.weight), (self.tag.bias, seed.tag.bias)):
                dst[:4].copy_(source)

    def forward(self, ids):
        from torch.nn import functional as F

        valid = ids.ne(0).unsqueeze(1)
        x = F.silu(self.stem(self.embed(ids).transpose(1, 2))) * valid
        for layer in self.layers:
            x = (x + F.silu(layer(x))) * valid
        scores = self.attend(x).masked_fill(~valid, -1e4).softmax(-1)
        pooled = torch.cat(
            ((scores @ x.transpose(1, 2)).flatten(1), x.masked_fill(~valid, -1e4).amax(-1)), -1
        )
        state = self.reduce(pooled)
        local = F.silu(self.local(x) + self.context(state).unsqueeze(-1))
        return (
            *self.frame(state).split((*map(len, LABELS), len(WORDS)), -1),
            self.tag(local.transpose(1, 2)),
        )

    @classmethod
    def load(cls, name):
        if not name.startswith(NAME + "_") or not name[len(NAME) + 1 :].isalnum():
            raise ValueError("invalid shared reader")
        d = restore(name)
        if d["schema"] != SCHEMA:
            raise ValueError("shared reader schema changed")
        model = cls(ContextReader(Verifier()))
        model.load_state_dict(d["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, text, *, threshold=0.94):
        if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
            return None
        *heads, present, tags = self(encode([text]))
        predictions = [v[0].softmax(-1).max(-1) for v in heads]
        action, target, day, period, weather = (int(v.indices) for v in predictions)
        if not action or (action == 3) != (target == 0) or (action == 2 and day):
            return None
        scores, labels = tags[0, 1:-1].softmax(-1).max(-1)
        confidence = min(
            float(scores.min()),
            float(present[0].abs().sigmoid().min()),
            *(float(v.values) for v in predictions),
        )
        if confidence < threshold:
            return None
        values = []
        spans = []
        for k, key in enumerate(WORDS, 1):
            loc = labels.eq(k).nonzero(as_tuple=True)[0]
            if bool(len(loc)) != bool(present[0, k - 1] > 0):
                return None
            if not len(loc):
                spans.append((0, 0))
                values.append("")
                continue
            left, right = int(loc[0]), int(loc[-1])
            if right - left + 1 != len(loc) or TARGETS[target] == key:
                return None
            spans.append((left + 1, right + 1))
            values.append(text[left : right + 1])
        if action == 3 and not any(values):
            return None
        return Reading(
            ACTIONS[action],
            TARGETS[target],
            DAYS[day],
            period,
            weather,
            tuple(values),
            confidence,
            tuple(spans),
        )
