"""Neural translation of a turn into an ordered, typed arithmetic proposal.

The same expression can be a literal, a report, a deferred request or a
calculation. The model predicts one current speech act and a sequence of
operator and operand labels. No expression is evaluated from source text.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .quantity_net import NUMBERS

NAME = "n1_expression"
WIDTH = 64
LIMIT = 94
VOCAB = 8192
INTENTS = ("other", "compute", "carry", "repeat", "quote", "reported", "wait", "invalid", "value")
FORMS = ("plain", "digits", "chinese", "equation")
TAGS = (
    "out",
    "number",
    "plus",
    "minus",
    "times",
    "split",
    "power",
    "open",
    "close",
    "square",
    "cube",
    "negative",
    "positive",
    "point",
    "continue",
    "percent",
)
SCHEMA = (INTENTS, FORMS, TAGS)


def token(c):
    # Digits share an input embedding. Their original values travel along
    # the lossless coordinate channel, never through a text prompt.
    if c.isdecimal():
        return 1
    if c in NUMBERS or c in "万亿":
        return 2
    return 3 + ord(c) % VOCAB


def encode(lines):
    n = max(map(len, lines))
    return torch.tensor([[token(c) for c in s] + [0] * (n - len(s)) for s in lines])


@dataclass(frozen=True)
class Reading:
    act: str
    form: str
    tokens: tuple
    confidence: float
    aligned: float
    form_score: float


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB + 3, WIDTH, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(WIDTH, WIDTH, 3, dilation=d, padding=d) for d in (1, 2, 4, 1)
        )
        self.drop = nn.Dropout(0.06)
        self.tags = nn.Conv1d(WIDTH, len(TAGS), 1)
        self.sense = nn.Sequential(
            nn.Linear(2 * WIDTH, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, len(INTENTS) + len(FORMS)),
        )

    def forward(self, x):
        mask = x.ne(0).float().unsqueeze(1)
        z = self.emb(x).transpose(1, 2)
        for layer in self.convs:
            z = (z + self.drop(torch.nn.functional.silu(layer(z)))) * mask
        v = torch.cat((z.amax(-1), z.sum(-1) / mask.sum(-1).clamp_min(1)), 1)
        return (*self.sense(v).split((len(INTENTS), len(FORMS)), 1), self.tags(z))

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("expression schema")
        m = cls()
        m.load_state_dict(data["model"])
        return m.eval()

    @torch.inference_mode()
    def interpret(self, texts):
        if not texts:
            return []
        acts, forms, tags = self(encode(texts))
        scores, classes = acts.softmax(1).max(1)
        certainty, format_ids = forms.softmax(1).max(1)
        confidence, labels = tags.softmax(1).max(1)
        out = []
        for i, t in enumerate(texts):
            act = INTENTS[int(classes[i])]
            form = FORMS[int(format_ids[i])]
            n = len(t)
            tokens = tuple(TAGS[j] for j in labels[i, :n].tolist())
            out.append(
                Reading(
                    act,
                    form,
                    tokens,
                    float(scores[i]),
                    float(confidence[i, :n].min()),
                    float(certainty[i]),
                )
            )
        return out
