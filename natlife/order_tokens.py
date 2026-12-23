"""Autoregressive Python emission from a learned set of semantic slots.

No grammar actions or compiler at inference. The network sees only a predicted
tuple and its own trailing tokens. Tokens are standard Python lexical units.
"""

from __future__ import annotations

import tokenize
from io import StringIO

import torch
from torch import nn

START = 0
END = 1
WINDOW = 20
LIMIT = 1800
WIDTH = 48


def lexical(source):
    tokens = tokenize.generate_tokens(StringIO(source).readline)
    return tuple(
        (t.type, t.string)
        for t in tokens
        if t.type not in (tokenize.COMMENT, tokenize.ENDMARKER, tokenize.NL)
    )


def source(tokens):
    if any(t == tokenize.ENDMARKER for t, _ in tokens):
        raise ValueError("external endmarker")
    try:
        return tokenize.untokenize(tokens).strip()
    except (IndexError, ValueError, IndentationError, AssertionError):
        return ""


def codes(entities, fields):
    return torch.tensor(
        [[field.index(x) for x, field in zip(plan, fields, strict=True)] for plan in entities]
    )


class NextToken(nn.Module):
    def __init__(self, size, fields):
        super().__init__()
        self.words = nn.Embedding(size, WIDTH)
        self.context = nn.Sequential(nn.Linear(WINDOW * WIDTH, 192), nn.SiLU(), nn.LayerNorm(192))
        self.slots = nn.ModuleList(nn.Embedding(len(field), 24) for field in fields)
        self.key = nn.Sequential(nn.Linear(len(fields) * 24, 128), nn.SiLU(), nn.Linear(128, 192))
        self.film = nn.Linear(192, 384)
        self.decide = nn.Sequential(
            nn.Linear(384, 240), nn.SiLU(), nn.LayerNorm(240), nn.Linear(240, size)
        )

    def condition(self, plans):
        return self.key(torch.cat([m(t) for m, t in zip(self.slots, plans.T, strict=True)], 1))

    def forward(self, history, context):
        normal = self.context(self.words(history).flatten(1))
        scale, shift = self.film(normal).chunk(2, 1)
        return self.decide(torch.cat((normal, context * scale + shift), 1))


class Emitter:
    def __init__(self, saved):
        self.alphabet = saved["alphabet"]
        if any(len(s) > 40 or "\n" in s.strip() for _, s in self.alphabet):
            raise ValueError("not lexical")
        self.fields = saved["fields"]
        self.net = NextToken(2 + len(self.alphabet), self.fields)
        self.net.load_state_dict(saved["model"])
        self.net.eval()

    @torch.inference_mode()
    def emit(self, plans):
        if not plans:
            return []
        ids = codes(plans, self.fields)
        representation = self.net.condition(ids)
        trails = torch.zeros(len(ids), WINDOW, dtype=torch.long)
        alive = list(range(len(ids)))
        paths = [[] for _ in plans]
        finished = [False for _ in plans]
        worst = [1.0 for _ in plans]
        for _ in range(LIMIT):
            likelihood, chosen = self.net(trails[alive], representation[alive]).softmax(-1).max(-1)
            trails[alive, :-1] = trails[alive, 1:].clone()
            trails[alive, -1] = chosen
            pending = []
            for idx, token, p in zip(alive, chosen.tolist(), likelihood.tolist(), strict=True):
                worst[idx] = min(worst[idx], p)
                if token == END:
                    finished[idx] = True
                elif token != START:
                    paths[idx].append(self.alphabet[token - 2])
                    pending.append(idx)
            if not pending:
                break
            alive = pending
        return [
            dict(
                answer=source(seq) if complete else "",
                eos=complete,
                tokens=len(seq),
                weakest=round(prob, 6),
            )
            for seq, complete, prob in zip(paths, finished, worst, strict=True)
        ]
