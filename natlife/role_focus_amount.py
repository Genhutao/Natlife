"""Read a requested portion and avoid contradicting it in the existing voice."""

import re
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .verbatim import encode

SIZES = ("none", "small", "large", "other")
AMOUNT_SCHEMA = (SIZES, 1)


@dataclass(frozen=True)
class Amount:
    text: str
    size: str
    confidence: float
    start: int
    end: int


class Measure(nn.Module):
    """A semantic size decision and two exact addresses on the original text."""

    def __init__(self):
        super().__init__()
        self.letters = nn.Embedding(4097, 24, padding_idx=0)
        self.local = nn.ModuleList(nn.Conv1d(24, 24, 3, padding=d, dilation=d) for d in (1, 1, 2))
        self.drop = nn.Dropout(0.06)
        self.span = nn.Linear(24, 2)
        self.pool = nn.Linear(24, 2)
        self.scale = nn.Sequential(nn.Linear(48, 40), nn.SiLU(), nn.Linear(40, len(SIZES)))

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        x = self.letters(torch.where(ids.ne(0), ids % 4096 + 1, 0))
        for layer in self.local:
            x = (x + self.drop(F.silu(layer(x.transpose(1, 2)).transpose(1, 2)))) * valid
        pooled = self.pool(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1) @ x
        return self.scale(pooled.flatten(1)), self.span(x).masked_fill(~valid, -1e4)

    @torch.inference_mode()
    def read(self, texts):
        logits, pointers = self(encode(texts))
        score, kind = logits.softmax(-1).max(-1)
        support, spans = pointers.softmax(1).max(1)
        results = []
        for i, text in enumerate(texts):
            size = SIZES[int(kind[i])]
            a, b = spans[i].tolist()
            value = text[a : b + 1] if size != "none" and a <= b else ""
            p = float(score[i]) if size == "none" else min(float(score[i]), float(support[i].min()))
            results.append(Amount(value, size, p, a, b + 1))
        return results


@torch.inference_mode()
def qualify(reader, c, proposal, text, variant, now, *, amount=None):
    """Only change the surface copy. The stored concept remains the original item."""
    from .referent_share_session import _voice
    from .role_goal_plan import VARIANTS
    from .word_sharing import SLOT

    if proposal is None or reader.measure is None or proposal.details["angle"] != "offer":
        return proposal
    quantity = amount or reader.measure.read([text])[0]
    if (
        quantity.size not in ("small", "large")
        or quantity.confidence < 0.87
        or not quantity.text.isalnum()
        or len(quantity.text) > 5
    ):
        return proposal
    value = proposal.witness.recall(c.system, c.turn, now) if proposal.witness else None
    if not value:
        return proposal
    choices = [
        c.system.sharing.voice.spell(("offer", *_voice(c, (variant + i) % len(VARIANTS))))
        for i in range(len(VARIANTS))
    ]
    # Check the quantity of each existing decoding. A directly attached
    # default measure may be replaced by the new one, never concatenated.
    # Another non-adjacent measure in the line is a conflict.
    choices = [line for line in choices if line and line.count(SLOT) == 1]
    if not choices:
        return proposal
    candidates = []
    for line in choices:
        # A performance aside and spoken dialogue can carry different
        # quantities. Check every phrase before selecting a realization.
        pieces = list(re.finditer(r"\w+", line))
        if not pieces:
            continue
        readings = reader.measure.read([piece.group() for piece in pieces])
        measures = [
            (part.start() + size.start, part.start() + size.end, size)
            for part, size in zip(pieces, readings, strict=True)
            if size.size != "none"
        ]
        if not measures:
            candidates.append((False, line))
        elif len(measures) == 1:
            start, end, scale = measures[0]
            if scale.text and end == line.index(SLOT) and scale.confidence >= 0.87:
                plain = line[:start] + line[end:]
                candidates.append((True, plain))
    revised = proposal.details.get("revision") == "amount"
    if candidates:
        _, line = min(candidates, key=lambda candidate: candidate[0] != revised)
        details = dict(
            proposal.details,
            amount=quantity.text,
            size=quantity.size,
            amount_confidence=round(quantity.confidence, 6),
        )
        return replace(proposal, text=line.replace(SLOT, quantity.text + value), details=details)
    return proposal
