"""A learned request head and typed path-to-text decoder for observed relations.

The head sees only the current utterance. Arguments come from the last
grounded question in the short-lived attention state. The decoder produces
individual symbols plus two copy addresses per edge. No transcript replay.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .growth_language import EDGES
from .neural_dialogue import restore
from .timeline import batch_text, decode

WIDTH = 40


class Attributor(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.alphabet = tuple(alphabet)
        self.tok = nn.Embedding(22024, 64, padding_idx=0)
        self.local = nn.Sequential(
            nn.Conv1d(64, 64, 5, padding=2), nn.GELU(), nn.Conv1d(64, 64, 3, padding=1), nn.GELU()
        )
        self.read = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.frame = nn.Linear(len(EDGES) + 2 + 4 + 2, 112)
        self.position = nn.Embedding(WIDTH, 112)
        self.write = nn.Sequential(
            nn.Linear(112, 176),
            nn.GELU(),
            nn.Linear(176, 128),
            nn.GELU(),
            nn.Linear(128, len(alphabet) + 4),
        )

    @classmethod
    def load(cls, name="n1_attribution"):
        data = restore(name)
        net = cls(data["alphabet"])
        net.load_state_dict(data["model"])
        return net.eval()

    def cue(self, ids):
        x = self.local(self.tok(ids).transpose(1, 2)).transpose(1, 2)
        valid = (ids > 0)[:, :, None]
        features = torch.cat(
            (x.masked_fill(~valid, -1e4).amax(1), (x * valid).sum(1) / valid.sum(1)), dim=-1
        )
        return self.read(features)[:, 0]

    def clause(self, relations, first, last, variant, cat):
        f = torch.cat(
            (
                F.one_hot(relations, len(EDGES)),
                first[:, None],
                last[:, None],
                F.one_hot(variant, 4),
                F.one_hot(cat, 2),
            ),
            dim=1,
        ).float()
        return self.write(F.gelu(self.frame(f)[:, None, :] + self.position.weight[None, :, :]))

    @torch.inference_mode()
    def requests(self, text):
        return self.cue(batch_text([text])[0]).sigmoid().item()

    @torch.inference_mode()
    def realize(self, words, edges, role, variant):
        n = len(edges)
        if not n or n + 1 != len(words):
            return "", False
        seq = torch.arange(n)
        scores = self.clause(
            torch.tensor(edges),
            seq.eq(0).long(),
            seq.eq(n - 1).long(),
            torch.full_like(seq, variant % 4),
            torch.full_like(seq, int(role == "cat")),
        )
        text = []
        for j, row in enumerate(scores.argmax(-1).tolist()):
            if 1 not in row:
                return "", False
            row = row[: row.index(1)]
            if 0 in row or row.count(2) != 1 or row.count(3) != 1:
                return "", False
            for k in row:
                text.append(decode(words[j + k - 2]) if k in (2, 3) else self.alphabet[k - 4])
        return "".join(text), True
