"""Read a self-correction as a proposed edit bound to the last observation.

The optional head has no access to the diary or candidate answers. The diary
may apply a proposed delta only to the immediately preceding observation,
never to a row inferred from an answer or to an earlier speaker's turn.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .occasion_dialogue import present
from .occasion_model import WORDS, Reading
from .occasion_verify_model import LIMIT, Verifier, encode
from .trace_context_dialogue import hear as regular_hear
from .trace_context_dialogue import resolve as regular_resolve

NAME = "n1_trace_context_repair"
PARENT = "occasion_verify_v6"
FIELDS = ("defer", "food", "place", "person", "feeling")
SCHEMA = ("bound-correction-1", FIELDS, "replaced", "replacement")


@dataclass(frozen=True)
class Edit:
    field: str
    old: str
    value: str
    confidence: float


class EditReader(nn.Module):
    def __init__(self, seed):
        super().__init__()
        for name in ("embed", "stem", "layers", "attend", "reduce", "context", "local"):
            setattr(self, name, getattr(seed, name))
        self.frame = nn.Linear(self.reduce[0].out_features, len(FIELDS) + 2)
        self.tag = nn.Linear(self.context.out_features, 3)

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
        return (*self.frame(state).split((len(FIELDS), 2), -1), self.tag(local.transpose(1, 2)))

    @classmethod
    def load(cls, name):
        if not name.startswith(NAME + "_") or not name[len(NAME) + 1 :].isalnum():
            raise ValueError("invalid edit reader")
        d = restore(name)
        if d.get("schema") != SCHEMA:
            raise ValueError("wrong edit reader schema")
        net = cls(Verifier())
        net.load_state_dict(d["model"])
        return net.eval()

    @torch.inference_mode()
    def read(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
            return None
        field, has_prior, tags = self(encode([text]))
        category, given = (x.softmax(-1)[0].max(-1) for x in (field, has_prior))
        if not int(category.indices):
            return None
        edges, labels = tags[0, 1:-1].softmax(-1).max(-1)
        confidence = min(float(category.values), float(given.values), float(edges.min()))
        if confidence < 0.96:
            return None
        spans = []
        for c in (1, 2):
            loc = labels.eq(c).nonzero(as_tuple=True)[0]
            if not len(loc):
                spans.append("")
                continue
            start, end = int(loc[0]), int(loc[-1])
            if end - start + 1 != len(loc):
                return None
            spans.append(text[start : end + 1])
        prior, value = spans
        if not value or prior == value or bool(prior) != bool(given.indices):
            return None
        return Edit(FIELDS[int(category.indices)], prior, value, confidence)


def attach(bank, name):
    if hasattr(bank, "edit_reader"):
        raise ValueError("edit reader already installed")
    bank.edit_reader = EditReader.load(name)
    bank.hear = hear
    return bank


def correction(bank, diary, text, day, turn):
    if (
        not diary
        or not diary.rows
        or diary.day != day
        or diary.turn + 1 != turn
        or diary.previous != diary.turn
        or diary.rows[-1].turn != diary.previous
    ):
        return None
    reader = getattr(bank, "edit_reader", None)
    if reader is None:
        return None
    proposal = reader.read(text)
    if not proposal:
        return None
    row = diary.rows[-1]
    current = row.get(proposal.field)
    if not current:
        return None
    prior = bank.decode(current)
    if proposal.old and proposal.old != prior:
        # An explicitly rejected value that belongs to another event cannot
        # direct a write to the most recent event.
        return bank.advance(diary, day, turn), None
    if prior == proposal.value:
        return bank.advance(diary, day, turn), None
    item = Reading(
        "amend",
        "none",
        -1,
        0,
        0,
        tuple(proposal.value if k == proposal.field else "" for k in WORDS),
        proposal.confidence,
        (),
    )
    updated, outcome = bank.step(diary, None, day, turn, parsed=item)
    if outcome is None:
        return updated, None
    if outcome.status != "amend" or not outcome.displaced:
        raise ValueError("an edit requires a displaced observation")
    return updated, outcome


def resolve(bank, diary, text, day, turn, *, background=False):
    revised = correction(bank, diary, text, day, turn)
    if revised is not None:
        return revised
    return regular_resolve(bank, diary, text, day, turn, background=background)


def hear(bank, diary, text, day, turn, *, available=True, forget=False, background=False):
    if available and not forget:
        revised = correction(bank, diary, text, day, turn)
        if revised is not None:
            state, out = revised
            return state, present(bank, state, out)
    return regular_hear(
        bank, diary, text, day, turn, available=available, forget=forget, background=background
    )
