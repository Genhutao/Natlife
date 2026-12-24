"""Learned edits to the immediately available, typed arithmetic proposal.

The reader assigns source and replacement spans, a speech act and a stance.
Only a structurally unique binding may produce a new program. This module
has no machine, session state or way to execute the proposal.
"""

from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import nn

from .expression import LIMIT, token
from .neural_dialogue import restore
from .request_program import Incomplete, compile_atoms, operands

NAME = "n1_expression_edit"
ACTIONS = ("other", "revise", "carry")
ATTITUDES = ("inherit", "plain", "describe", "no_result", "permission", "silent")
OPS = ("plus", "minus", "times", "split")
PARTS = (*OPS, "number", "point", "continue")
TAGS = ("out", "relation") + tuple(side + part for side in ("old_", "new_") for part in PARTS)
SCHEMA = (ACTIONS, ATTITUDES, TAGS)
WIDTH = 40


@dataclass(frozen=True)
class Edit:
    action: str
    program: object
    attitude: str
    confidence: float
    fail: str = ""


def _spans(text, labels):
    if len(text) != len(labels) or any(
        c.isdecimal() and tag not in ("old_number", "new_number")
        for c, tag in zip(text, labels)
    ):
        raise Incomplete
    for prefix in ("old_", "new_"):
        indices = [i for i, label in enumerate(labels) if label.startswith(prefix)]
        if not indices:
            yield ()
            continue
        lo, hi = indices[0], indices[-1] + 1
        tags = [tag.removeprefix(prefix) for tag in labels[lo:hi]]
        yield tuple(operands(text[lo:hi], tags))


def _unique(surface, source):
    indices = [i for i, value in enumerate(surface) if value == source]
    if len(indices) != 1:
        raise Incomplete
    return indices[0]


def _tail(atoms):
    return len(atoms) == 2 and atoms[0] in OPS and isinstance(atoms[1], Fraction)


def revise(previous, old, new):
    """Resolve references on the previous surface, then recompute precedence."""
    surface = previous.surface
    if len(new) == 1 and isinstance(new[0], Fraction):
        if len(old) != 1 or not isinstance(old[0], Fraction):
            raise Incomplete
        i = _unique(surface, old[0])
        width = 1
    elif (len(new) == 1 and new[0] in OPS) or _tail(new):
        if old:
            if not (len(old) == 1 and old[0] in OPS or _tail(old)):
                raise Incomplete
            matches = [i for i in range(len(surface)) if surface[i : i + len(old)] == old]
        else:
            matches = [i for i, atom in enumerate(surface) if atom in OPS or atom == "power"]
        if len(matches) != 1 or surface[matches[0]] not in OPS:
            raise Incomplete
        i = matches[0]
        width = len(new)
        if width == 2 and not _tail(surface[i : i + 2]):
            raise Incomplete
    else:
        raise Incomplete
    return compile_atoms(
        surface[:i] + new + surface[i + width :],
        chained=previous.previous and i != 0,
    )


def bind(action, previous, result, old, new):
    if action == "revise":
        return revise(previous, old, new)
    if action != "carry" or old or not _tail(new):
        raise Incomplete
    if result is None:
        raise LookupError("missing previous result")
    return compile_atoms((result, *new), chained=True)


class Editor(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.emb = nn.Embedding(len(vocab) + 2, WIDTH, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.Conv1d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)
        )
        self.dropout = nn.Dropout(0.07)
        self.tags = nn.Conv1d(WIDTH, len(TAGS), 1)
        self.sense = nn.Sequential(
            nn.Linear(2 * WIDTH, 80), nn.SiLU(), nn.Dropout(0.09),
            nn.Linear(80, len(ACTIONS) + len(ATTITUDES)),
        )

    def encode(self, texts):
        n = max(map(len, texts))
        return torch.tensor([
            [self.vocab.get(token(c), 1) for c in text] + [0] * (n - len(text))
            for text in texts
        ])

    def forward(self, x):
        mask = x.ne(0).unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.layers:
            z = (z + self.dropout(nn.functional.silu(layer(z)))) * mask
        pooled = torch.cat((z.clamp_min(0).amax(-1), z.sum(-1) / mask.sum(-1).clamp_min(1)), 1)
        return (*self.sense(pooled).split((len(ACTIONS), len(ATTITUDES)), 1), self.tags(z))

    @classmethod
    def load(cls, name=NAME):
        state = restore(name)
        if state["schema"] != SCHEMA:
            raise ValueError("expression edit schema")
        model = cls(state["vocab"])
        model.load_state_dict(state["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, text, previous, result=None):
        if not previous or not text or len(text) > LIMIT:
            return None
        acts, attitudes, tags = self(self.encode([text]))
        confidence, k = acts[0].softmax(0).max(0)
        action = ACTIONS[int(k)]
        if action == "other" or confidence < 0.97:
            return None
        score, a = attitudes[0].softmax(0).max(0)
        stance = ATTITUDES[int(a)]
        certainty, labels = tags[0].softmax(0).max(0)
        relation = labels.eq(TAGS.index("relation"))
        if not relation.any() or certainty[relation].min() < 0.85:
            return None
        strength = float(min(confidence, score, certainty.min()))
        try:
            if score < 0.78 or certainty.min() < 0.64:
                raise Incomplete
            old, new = _spans(text, tuple(TAGS[i] for i in labels.tolist()))
            program = bind(action, previous, result, old, new)
        except Incomplete:
            return Edit(action, None, stance, strength, "clarify")
        except LookupError:
            return Edit(action, None, stance, strength, "unresolved")
        return Edit(action, program, stance, strength)
