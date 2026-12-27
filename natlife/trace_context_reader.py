"""Current-utterance head for the difference between a habit and an occasion.

The model gets a single string. It predicts the requested memory speed, the
field to recover and the other named conditions independently of any diary.
It cannot write memory. Uncertain frames go back to the original reader.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .occasion_model import DAYS, PERIODS, WEATHER, WORDS, Reading
from .occasion_verify_model import LIMIT, Verifier, encode

NAME = "n1_trace_context"
PARENT = "occasion_verify_v6"
ACTS = ("defer", "query", "habit")
TARGETS = ("none", "food", "person", "place")
FIELDS = ("person", "place", "food")
CATEGORIES = (ACTS, TARGETS, DAYS, PERIODS, WEATHER, tuple(range(8)))
SCHEMA = ("contextual-recall-1", CATEGORIES, FIELDS)


@dataclass(frozen=True)
class Proposal:
    frame: Reading | None
    score: float
    action: str


class ContextReader(nn.Module):
    def __init__(self, seed):
        super().__init__()
        for name in ("embed", "stem", "layers", "attend", "reduce", "context", "local"):
            setattr(self, name, getattr(seed, name))
        self.frame = nn.Linear(self.reduce[0].out_features, sum(map(len, CATEGORIES)))
        self.tag = nn.Linear(self.context.out_features, len(FIELDS) + 1)

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(1)
        x = F.silu(self.stem(self.embed(ids).transpose(1, 2))) * valid
        for layer in self.layers:
            x = (x + F.silu(layer(x))) * valid
        att = self.attend(x).masked_fill(~valid, -1e4).softmax(-1)
        pooled = torch.cat(
            ((att @ x.transpose(1, 2)).flatten(1), x.masked_fill(~valid, -1e4).amax(-1)), -1
        )
        state = self.reduce(pooled)
        local = F.silu(self.local(x) + self.context(state).unsqueeze(-1))
        return (
            *self.frame(state).split(tuple(map(len, CATEGORIES)), -1),
            self.tag(local.transpose(1, 2)),
        )

    @classmethod
    def load(cls, name=NAME):
        if not name.startswith(NAME) or not name.replace("_", "").isalnum():
            raise ValueError("unrecognized context head")
        checkpoint = restore(name)
        if checkpoint.get("schema") != SCHEMA:
            raise ValueError("context schema mismatch")
        net = cls(Verifier())
        net.load_state_dict(checkpoint["model"])
        return net.eval()

    @torch.inference_mode()
    def read(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
            return Proposal(None, 0.0, "defer")
        *heads, tags = self(encode([text]))
        votes = [x.softmax(-1)[0].max(0) for x in heads]
        mode, target, day, period, weather, present = [int(z.indices) for z in votes]
        action = ACTS[mode]
        if not mode:
            return Proposal(None, float(votes[0].values), action)
        score, predicted = tags.softmax(-1)[0, 1:-1].max(-1)
        confidence = min(float(score.min()), *(float(v.values) for v in votes))
        if confidence < 0.90 or not target or (mode == 2 and day != 0):
            return Proposal(None, confidence, action)
        values = {}
        actual = 0
        spans = []
        for k, label in enumerate(FIELDS, 1):
            positions = predicted.eq(k).nonzero(as_tuple=True)[0]
            if not len(positions):
                spans.append((0, 0))
                continue
            first, last = int(positions[0]), int(positions[-1])
            if last + 1 - first != len(positions):
                return Proposal(None, confidence, action)
            values[label] = text[first : last + 1]
            spans.append((first + 1, last + 1))
            actual |= 1 << (k - 1)
        if present != actual or TARGETS[target] in values:
            return Proposal(None, confidence, action)
        # This head only claims a grounded, non-elliptical memory question.
        # Category-only requests need the existing independent class reader.
        if not (values or day or period or weather):
            return Proposal(None, confidence, action)
        row = Reading(
            action,
            TARGETS[target],
            DAYS[day],
            period,
            weather,
            tuple(values.get(k, "") for k in WORDS),
            confidence,
            tuple(spans),
        )
        return Proposal(row, confidence, action)


def interpret(bank, current, text, budget):
    """Only handles a positive query prediction, without looking at possible answers."""
    reader = getattr(bank, "context_reader", None)
    if reader is None:
        return None
    inferred = reader.read(text).frame
    if inferred is None:
        return None
    # A coarse class is not a literal, even if our new reader isolated its
    # surface span. Preserve that distinction and its independent check.
    if inferred.attrs().get("food") and bank.hint is not None:
        hint = bank.hint.infer(text)
        if hint and hint.mode == "general":
            return None
    try:
        anchors = bank.unpack(inferred, current.day, current.turn, False)
    except ValueError:
        return None
    focus = bank.question(current, inferred, anchors)
    if focus is None:
        return None
    return bank.answer(current, focus, budget=budget)
