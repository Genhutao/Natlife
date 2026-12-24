"""N1 local path expert. Scoring never calls the teaching renderer or runs code."""

from __future__ import annotations

import re
import torch
from torch import nn

LEXEME = re.compile(r"[^\S\n]+|[a-zA-Z_0-9]+|.", re.S)
BOS = "<start>"
EOS = "<end>"
CONTEXT = 24


def ngrams(text):
    text = re.sub(r"\s+", "", text.lower())
    return {text[i:i + n] for n in (1, 2, 3) for i in range(len(text) - n + 1)}


class Reader(nn.Module):
    def __init__(self, size, widths):
        super().__init__()
        self.widths = widths
        self.pool = nn.EmbeddingBag(size, sum(widths), mode="sum", padding_idx=0)
        nn.init.zeros_(self.pool.weight)

    def forward(self, x):
        return self.pool(x).split(self.widths, dim=-1)


class Emitter(nn.Module):
    """Autoregressive variable-order suffix model with learned semantic feature splits."""
    def __init__(self, size, vocabulary):
        super().__init__()
        self.table = nn.Embedding(size, vocabulary)
        nn.init.zeros_(self.table.weight)

    def forward(self, x):
        return self.table(x)


def encode(text, words):
    return sorted(words[x] for x in ngrams(text) if x in words) or [0]


def feature(prefix, fields, gates):
    for n in range(1, min(CONTEXT, len(prefix)) + 1):
        gate = gates.get(tuple(prefix[-n:]))
        if gate is not None:
            axis, offset = gate
            return offset + (fields[axis] if axis >= 0 else 0)
    return None


class Writer:
    def __init__(self, package):
        self.words = package["words"]
        self.gates = package["gates"]
        self.vocab = package["vocab"]
        self.reader = Reader(1 + len(self.words), package["widths"])
        self.emitter = Emitter(package["size"], len(self.vocab))
        self.reader.load_state_dict(package["reader"])
        self.emitter.load_state_dict(package["emitter"])
        self.reader.eval()
        self.emitter.eval()

    @torch.no_grad()
    def decode(self, fields):
        ids = [self.vocab.index(BOS)]
        for _ in range(768):
            row = feature(ids, fields, self.gates)
            if row is None:
                return ""
            token = int(self.emitter(torch.tensor(row)).argmax())
            if not token or token == self.vocab.index(BOS):
                return ""
            if self.vocab[token] == EOS:
                return "".join(self.vocab[i] for i in ids[1:])
            ids.append(token)
        return ""

    @torch.no_grad()
    def generate(self, question, control=None):
        encoded = torch.tensor([encode(question, self.words)])
        fields = [int(x.argmax()) for x in self.reader(encoded)]
        if control == "without_monitor":
            fields[3] = 0
        elif control == "without_resource":
            fields[1:3] = [0, 0]
        elif control == "blank":
            fields = [0] * len(fields)
        elif control is not None:
            raise ValueError("unknown intervention")
        return self.decode(fields), fields

