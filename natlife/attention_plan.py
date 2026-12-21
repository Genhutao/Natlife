"""Learned separation of current topic, short focus, delayed answer and consent to speak."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import SIGNALS
from .neural_dialogue import restore
from .preference_model import DETAILS
from .preference_model import KINDS as TOPICS

AFFINITIES = ("stories", "links", "company_interest", "play")
QUESTS = (
    "pass",
    *AFFINITIES,
    *DETAILS,
    "aspiration",
    "ability",
    "limits",
    "definition",
    "affection",
    "understand",
    "company",
    "about",
    "state",
    "continuity",
    "evidence",
)
MODIFIERS = (
    "hesitation",
    "listening",
    "short_yes",
    "short_company",
    "short_affection",
    "example_stories",
    "example_links",
    "example_company",
    "example_play",
    "reason_stories",
    "reason_links",
    "reason_company",
    "reason_play",
    "which",
)
STYLES = QUESTS + MODIFIERS
UPDATE = ("replace", "retain", "drop")
DRIVE = ("quiet", "consider", "report")
OUTPUTS = (STYLES, UPDATE, SIGNALS)


@dataclass(frozen=True)
class Turn:
    question: str
    source: int
    day: int
    choice: int = 0


@dataclass(frozen=True)
class Plan:
    style: str
    update: str
    signal: str
    confidence: float


class FocusPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(len(TOPICS) + len(QUESTS) + len(AFFINITIES) + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.output = nn.ModuleList(nn.Linear(128, len(v)) for v in OUTPUTS)
        self.agenda = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, len(DRIVE)))

    def forward(self, topic, past, interests, gap, role, current):
        x = torch.cat((topic, past, interests, gap[:, None], role[:, None], current[:, None]), 1)
        h = self.layer(x)
        return tuple(head(h) for head in self.output)

    @classmethod
    def load(cls):
        x = restore("n1_focus_dialogue")
        if x["labels"] != (TOPICS, QUESTS, OUTPUTS, DRIVE):
            raise ValueError("different topic labels")
        net = cls()
        net.load_state_dict(x["model"])
        return net.eval()

    def plan(self, topic, previous, affinity, turn, day, role, current):
        def one(value, labels):
            return F.one_hot(torch.tensor([labels.index(value)]), len(labels)).float()

        past = "pass" if previous is None else previous.question
        gap = 8 if previous is None or day != previous.day else min(8, turn - previous.source)
        stamps = [torch.tensor([v], dtype=torch.float32) for v in (gap / 8, role != "none", current)]
        out = self(one(topic, TOPICS), one(past, QUESTS), affinity[None], *stamps)
        items = [x.softmax(-1).max(1) for x in out]
        return Plan(
            *(v[int(i)] for v, (_, i) in zip(OUTPUTS, items, strict=True)),
            min(float(p) for p, _ in items),
        )

    def consider(self, score, depth, lag, ticks, free, evidence, sent, opened):
        x = torch.tensor(
            [
                [
                    score,
                    min(depth, 6) / 6,
                    min(lag, 6) / 6,
                    min(ticks, 4) / 4,
                    free,
                    evidence,
                    sent,
                    opened,
                ]
            ],
            dtype=torch.float32,
        )
        p, k = self.agenda(x).softmax(-1).max(-1)
        return DRIVE[int(k)], float(p)
