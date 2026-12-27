"""Learn to consult different text spans at different causal AST decisions.

Only the loss sees paired descriptions or divergence locations. At inference
the network reads a single question, a causal prefix and, on the second pass,
the unmodified parent revision context. No examples or lookup tables of plans
or programs accompany the weights.
"""

from __future__ import annotations

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from .program_binder import CONTROL, WORDS
from .program_repair import CONTEXT

WIDTH = 80
LATENT = 48
HISTORY = 72


class Field(nn.Module):
    """Combine neighboring character and phrase evidence without leaking padding."""

    def __init__(self, gap):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH * 2, 3, dilation=gap, padding=gap)
        self.project = nn.Linear(WIDTH, WIDTH)

    def forward(self, inputs, padding):
        h = self.norm(inputs).masked_fill(padding, 0)
        moved = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return (inputs + self.project(F.glu(moved, -1))).masked_fill(padding, 0)


class Cues(nn.Module):
    """A learned prefix-to-text attention head, shared by both writing passes."""

    def __init__(self, terms, actions):
        super().__init__()
        self.adapt = nn.Embedding(terms, 16, padding_idx=0)
        self.read = nn.Sequential(
            nn.LayerNorm(2 * (WORDS + 16)), nn.Linear(2 * (WORDS + 16), WIDTH)
        )
        self.fields = nn.ModuleList(Field(gap) for gap in (1, 2, 5))
        self.text = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, LATENT * 2))
        self.prefix = nn.GRU(CONTEXT + len(CONTROL), HISTORY, batch_first=True)
        self.query = nn.Sequential(nn.LayerNorm(HISTORY), nn.Linear(HISTORY, LATENT))
        self.combine = nn.Sequential(
            nn.Linear(3 * LATENT, 96), nn.SiLU(), nn.LayerNorm(96)
        )
        self.emit = nn.Linear(96, actions, bias=False)
        nn.init.zeros_(self.emit.weight)
        self.register_buffer(
            "ranges", torch.tensor(CONTROL, dtype=torch.float32), persistent=False
        )

    def evidence(self, x, old):
        padding = x[:, :, 0].eq(0)
        joined = torch.cat((old, self.adapt(x)), dim=-1)
        words = torch.cat((joined[:, :, 0], joined[:, :, 1:].sum(2)), dim=-1)
        mask = padding.unsqueeze(-1)
        h = self.read(words).masked_fill(mask, 0)
        for field in self.fields:
            h = field(h, mask)
        key, values = self.text(h).chunk(2, dim=-1)
        return key.transpose(1, 2), values, padding

    def decisions(self, context, states, history=None):
        # All columns are observed before the current output action. No target
        # embedding, absolute teacher step or lookahead enters the query.
        counts = states[:, :, 4:].float() / self.ranges
        h, final = self.prefix(torch.cat((context, counts), dim=-1), history)
        return self.query(h), final

    def score(self, encoded, queries):
        keys, values, padding = encoded
        score = (queries @ keys) * LATENT**-0.5
        weights = score.masked_fill(padding[:, None], -torch.inf).softmax(-1)
        focus = weights @ values
        z = self.combine(torch.cat((queries, focus, queries * focus), dim=-1))
        residual = self.emit(z)
        return residual, weights


class Conditional(nn.Module):
    def __init__(self, frozen, head):
        super().__init__()
        self.frozen = frozen.eval().requires_grad_(False)
        self.head = head
        self.terms = frozen.engine.words.num_embeddings

    def parent_ids(self, x):
        # The old input alphabet remains fixed. Additional single characters
        # have their own learned embeddings only on the new path.
        fresh = x.ge(self.terms)
        if fresh[:, :, 1:].any():
            raise ValueError("only unigram vocabulary extension is allowed")
        return x.masked_fill(fresh, 1)

    def encode(self, x, *, mode="draft", draft=None):
        raw = self.parent_ids(x)
        parent = self.frozen.encode(raw, mode=mode, draft=draft)
        extra = self.head.evidence(x, self.frozen.engine.words(raw))
        return parent, extra

    def forward(self, enc, states, hidden=None, **options):
        parent, clues = enc
        prior, history = hidden if hidden is not None else (None, None)
        old, previous = self.frozen(parent, states, prior, **options)
        q, state = self.head.decisions(self.frozen.context(states), states, history)
        scores, _ = self.head.score(clues, q)
        return old + scores, (previous, state)


def attach(writer, head, extra):
    if isinstance(writer.net, Conditional):
        raise TypeError("duplicate conditioning")
    base = len(writer.vocab) + 2
    if (
        writer.net.engine.words.num_embeddings != base
        or len(extra) != len(set(extra))
        or any(len(c) != 1 or c in writer.vocab for c in extra)
        or head.adapt.num_embeddings != base + len(extra)
        or head.emit.out_features != len(writer.symbols)
    ):
        raise ValueError("incompatible extension")
    candidate = copy(writer)
    candidate.vocab = {**writer.vocab, **{c: base + i for i, c in enumerate(extra)}}
    candidate.net = Conditional(writer.net, head)
    return candidate
