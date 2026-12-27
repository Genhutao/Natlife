"""Shared contextual language pretraining for the frozen causal AST writer.

The additional inference parameters see only text embeddings. They have no
program vocabulary, algorithm selector, training-example memory or execution.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .program_binder import WORDS

WIDTH = 64
SLOTS = 6


class Local(nn.Module):
    """Position-sensitive local features at progressively wider receptive fields."""

    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, 2 * WIDTH, 3, padding=dilation, dilation=dilation)
        self.out = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, pad):
        inputs = self.norm(x).masked_fill(pad, 0)
        mixed = self.conv(inputs.transpose(1, 2)).transpose(1, 2)
        return (x + self.out(F.glu(mixed, dim=-1))).masked_fill(pad, 0)


class Language(nn.Module):
    """Contextualize characters and overlapping n-grams before all text attention."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(2 * WORDS), nn.Linear(2 * WORDS, WIDTH))
        self.layers = nn.ModuleList(Local(d) for d in (1, 3, 7))
        self.norm = nn.LayerNorm(WIDTH)
        self.pool = nn.Linear(WIDTH, SLOTS)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gate = nn.Linear(2 * WIDTH, WIDTH)
        self.out = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WORDS, bias=False)
        )
        nn.init.zeros_(self.out[-1].weight)

    def forward(self, words, mask):
        pad = mask[:, :, None]
        unigrams, phrases = words[:, :, 0], words[:, :, 1:].sum(2)
        x = self.input(torch.cat((unigrams, phrases), -1)).masked_fill(pad, 0)
        for layer in self.layers:
            x = layer(x, pad)
        z = self.norm(x).masked_fill(pad, 0)
        logits = self.pool(z).transpose(1, 2).masked_fill(mask[:, None], -torch.inf)
        # Padding contributes neither local context nor a pooled semantic value.
        parts = logits.softmax(-1) @ z
        align = self.query(z) @ self.key(parts).transpose(1, 2) * WIDTH**-0.5
        context = align.softmax(-1) @ parts
        gate = self.gate(torch.cat((z, context), -1)).sigmoid()
        residual = self.out(z + gate * context).masked_fill(pad, 0)
        return torch.cat(((unigrams + residual)[:, :, None], words[:, :, 1:]), dim=2)


class ContextWords(nn.Module):
    def __init__(self, raw, language):
        super().__init__()
        self.raw = raw
        self.language = language

    def forward(self, inputs):
        return self.language(self.raw(inputs), inputs[:, :, 0].eq(0))


def attach(writer, language):
    """The caller owns this writer. Do not change a separate reference branch."""
    engine = writer.net.engine
    if isinstance(engine.words, ContextWords):
        raise TypeError("language encoder already attached")
    writer.net.eval().requires_grad_(False)
    engine.words = ContextWords(engine.words, language)
    return writer
