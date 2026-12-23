"""A read-only conceptual address learned from the *current* action or question.

A direction is a secondary index into existing evidence, never a target.
The lexical witness survives independently. Learned spans include the verb
for actions but exclude it for foods. Specific phrases never become coarse
queries solely because a more precise lexical search failed.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .reverie import CHARS, LIMIT, encode

NAME = "n1_occasion_hint"
GROUPS = (
    "none",
    "noodles",
    "bread",
    "dumpling",
    "porridge",
    "rice",
    "fruit",
    "soup",
    "bun",
    "cake",
    "coffee",
    "tea",
    "milk_tea",
    "music",
    "sing",
    "read",
    "movies",
    "walk",
    "ride",
    "photo",
    "swim",
    "hike",
    "ball",
)
FOOD_END = GROUPS.index("coffee")
MODES = ("pass", "value", "record", "general", "specific")
TARGETS = ("none", "person", "place", "day", "period", "weather", "feeling")


@dataclass(frozen=True)
class Hint:
    mode: str
    code: int
    target: str
    value: str
    scores: tuple

    @property
    def field(self):
        return "food" if self.code < FOOD_END else "activity"


class HintReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(CHARS + 1, 40, padding_idx=0)
        self.locate = nn.Sequential(
            nn.Conv1d(40, 56, 5, padding=2), nn.SiLU(), nn.Conv1d(56, 56, 5, padding=2), nn.SiLU()
        )
        self.label = nn.Conv1d(56, 2, 1)
        self.read = nn.Sequential(
            nn.Linear(112, 112),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(112, len(MODES) + len(GROUPS) + len(TARGETS)),
        )

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(1)
        x = self.locate(self.embedding(tokens).transpose(1, 2))
        tags = self.label(x)
        weight = tags.softmax(1)[:, 1:] * mask
        pooled = torch.cat([(x * mask).amax(2), (x * weight).sum(2) / weight.sum(2).clamp_min(1)], 1)
        return (*self.read(pooled).split((len(MODES), len(GROUPS), len(TARGETS)), 1), tags)

    @classmethod
    def load(cls, name=NAME):
        checkpoint = restore(name)
        if checkpoint["schema"] != (MODES, GROUPS, TARGETS):
            raise ValueError("incompatible conceptual cue")
        net = cls()
        net.load_state_dict(checkpoint["model"])
        return net.eval()

    @torch.inference_mode()
    def infer(self, text):
        if not text or len(text) > LIMIT:
            return None
        *rows, tags = self(encode([text]))
        votes = [r[0].softmax(0).max(0) for r in rows]
        mode, concept, target = (int(v.indices) for v in votes)
        if not mode or not concept:
            return None
        p = tags[0, :, : len(text)].softmax(0)
        present = p.argmax(0).tolist()
        value = "".join(c for c, v in zip(text, present, strict=True) if v)
        scores = tuple(float(v.values) for v in votes) + (float(p.amax(0).min()),)
        return Hint(MODES[mode], concept, TARGETS[target], value, scores)
