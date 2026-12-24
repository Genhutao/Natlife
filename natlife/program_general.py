"""Predict lexical actions from raw text. No course, judge, labels or code templates."""

from __future__ import annotations

import torch
from torch import nn

from .program_semantic import Reader, Writer, encode


class Aligned(nn.Module):
    """Two heads over aligned positions. A slot may be absent from a program."""

    def __init__(self, presence, symbols, vocab):
        super().__init__()
        self.present = nn.Embedding(presence, 2)
        self.symbol = nn.Embedding(symbols, vocab)
        nn.init.zeros_(self.present.weight)
        nn.init.zeros_(self.symbol.weight)

    def forward(self, a, b):
        return self.present(a), self.symbol(b)


def index(gate, fields):
    axis, first, observed = gate
    value = fields[axis] if axis >= 0 else 0
    return first + observed.index(value) if value in observed else None


class Generator:
    def __init__(self, package, branch="local"):
        language = package["whole" if branch == "whole" else "local"]
        self.words = language["words"]
        self.reader = Reader(1 + len(self.words), language["widths"])
        self.reader.load_state_dict(language["reader"])
        self.reader.eval()
        self.branch = branch
        if branch == "suffix":
            self.decoder = Writer(dict(**language, **package["suffix"]))
        elif branch in ("local", "whole", "heap_only", "no_coupon", "no_history"):
            data = package["aligned"]
            self.slots = data["slots"]
            self.vocab = data["vocab"]
            self.model = Aligned(*data["sizes"], len(self.vocab))
            self.model.load_state_dict(data["model"])
            self.model.eval()
        else:
            raise ValueError("unknown branch")

    @torch.no_grad()
    def decode(self, fields):
        if self.branch == "suffix":
            return self.decoder.decode(fields)
        ids = [index(presence, fields) for presence, _ in self.slots]
        if None in ids:
            return ""
        active = self.model.present(torch.tensor(ids)).argmax(-1).tolist()
        ids = [index(gate, fields) for (_, gate), use in zip(self.slots, active, strict=True) if use]
        if None in ids or not ids:
            return ""
        letters = self.model.symbol(torch.tensor(ids)).argmax(-1).tolist()
        return "".join(self.vocab[i] for i in letters)

    @torch.no_grad()
    def generate(self, text):
        pieces = torch.tensor([encode(text, self.words)])
        fields = [int(row.argmax()) for row in self.reader(pieces)]
        if self.branch == "heap_only":
            fields[:2] = [0, 0]
        elif self.branch == "no_coupon":
            fields[2:4] = [0, 0]
        elif self.branch == "no_history":
            fields[4] = 0
        return self.decode(fields), fields
