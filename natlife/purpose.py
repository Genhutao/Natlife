"""Attribute an explanation to its speaker and distinguish an unrealized request.

There is no access to history text. A phase one-hot characterizes the
available evidence. The assertion, its positive content and a possible
excluded explanation have different heads and different supervision.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .expression import LIMIT, encode
from .neural_dialogue import restore

NAME = "n1_purpose"
PHASES = ("empty", "task", "asking", "guess", "affirmed", "excluded", "possible")
ACTS = (
    "other",
    "state",
    "deny",
    "replace",
    "suppose",
    "attribute",
    "confirm",
    "withdraw",
    "ask",
    "guess",
    "recall",
    "exclude",
    "check",
    "speak",
    "read",
    "inquire",
)
MOTIVES = (
    "none",
    "speed",
    "meaning",
    "choice",
    "precision",
    "attention",
    "memory",
    "playful",
    "response",
    "trial",
    "companionship",
)
SCHEMA = (ACTS, MOTIVES, MOTIVES)
WIDTHS = tuple(map(len, SCHEMA))


@dataclass(frozen=True)
class Sense:
    act: str
    motive: str
    negative: str
    score: float
    valid: bool


class Purpose(nn.Module):
    """Self-attentive argument heads over a single utterance and a transient state."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8195, 56, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(56, 56, 3, dilation=d, padding=d) for d in (1, 2, 4, 1))
        self.drop = nn.Dropout(0.07)
        self.attention = nn.Conv1d(56, 4, 1)
        self.labels = nn.Sequential(
            nn.Linear(56 * 5 + len(PHASES), 160),
            nn.SiLU(),
            nn.Dropout(0.09),
            nn.Linear(160, sum(WIDTHS)),
        )

    def forward(self, x, phase):
        use = x.ne(0).unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.convs:
            z = (z + self.drop(torch.nn.functional.silu(layer(z)))) * use
        weights = self.attention(z).masked_fill(~use, -1e4).softmax(-1)
        features = torch.cat(((weights @ z.transpose(1, 2)).flatten(1), z.amax(2), phase), dim=1)
        return self.labels(features).split(WIDTHS, dim=-1)

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != (SCHEMA, PHASES):
            raise ValueError("invalid motive signatures")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def read(self, text, phase):
        if not text or len(text) > LIMIT:
            return Sense("other", "none", "none", 0.0, False)
        x = encode([text])
        scores = self(x, torch.tensor([[float(phase == p) for p in PHASES]]))
        top = [y[0].softmax(0).max(0) for y in scores]
        a, m, n = [s[int(v.indices)] for s, v in zip(SCHEMA, top, strict=True)]
        p = min(float(v.values) for v in top)
        valid = (
            (m != "none") == (a in ("state", "replace", "suppose", "attribute", "check"))
            and (n != "none") == (a in ("deny", "replace"))
            and (m == "none" or m != n)
        )
        return Sense(a, m, n, p, valid and p >= 0.91)
