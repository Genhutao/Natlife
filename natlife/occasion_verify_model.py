"""A read-only speech act and span encoder for checking an episodic claim.

The encoder has no access to stored events. It predicts the requested field,
polarity, which spans are present, and whether a food is a class or a literal.
The target's proposed value is *not* a lookup constraint.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .occasion_hint import FOOD_END, GROUPS
from .occasion_model import PERIODS, WEATHER

NAME = "occasion_verify_v1"
LIMIT = 56
ACTS = ("pass", "block", "ask", "check", "claim")
FIELDS = ("none", "person", "place", "food", "weather", "day", "period")
TAGS = ("outside", "person", "place", "food", "weather", "time")
FOODS = ("none", "exact", *GROUPS[1:FOOD_END])
DAYS = (-1, 0, 1, 2, 3, 4, 5, 6, 7)
LABELS = (
    ACTS, FIELDS, (False, True), FOODS, WEATHER, DAYS, PERIODS, tuple(range(1 << (len(TAGS) - 1)))
)
SCHEMA = ("verification-1", *LABELS, TAGS)


def encode(lines):
    """One position per character. Unknown symbols retain a copyable position."""
    width = max(map(len, lines)) + 2
    if width > LIMIT + 2:
        raise ValueError("utterance too long")
    def letter(c):
        k = ord(c)
        if 0x4E00 <= k < 0xA000:
            return 4 + k - 0x4E00
        if k < 256 or 0x3000 <= k < 0x3100 or 0xFF00 <= k <= 0xFFFF:
            return 21000 + (k & 255) + 256 * (int(k >= 0x3000) + int(k >= 0xFF00))
        return 3
    return torch.tensor([
        [1, *(letter(c) for c in s), 2, *([0] * (width - len(s) - 2))] for s in lines
    ], dtype=torch.long)


@dataclass(frozen=True)
class Frame:
    act: str
    target: str
    negative: bool
    food: str
    weather: int
    day: int
    period: int
    spans: tuple
    confidence: float
    reliable: bool

    def fields(self, today):
        values = {k: v for k, v in self.spans if k in ("person", "place", "food")}
        if self.weather:
            values["weather"] = WEATHER[self.weather]
        if self.day >= 0:
            values["day"] = str(today - self.day)
        if self.period:
            values["period"] = PERIODS[self.period]
        return values


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(21768, 28, padding_idx=0)
        self.stem = nn.Conv1d(28, 64, 5, padding=2)
        self.layers = nn.ModuleList((
            nn.Conv1d(64, 64, 5, padding=2),
            nn.Conv1d(64, 64, 5, padding=2),
            nn.Conv1d(64, 64, 3, padding=2, dilation=2),
        ))
        self.attend = nn.Conv1d(64, 4, 1)
        self.reduce = nn.Sequential(nn.Linear(320, 144), nn.SiLU(), nn.Dropout(0.08))
        self.head = nn.Linear(144, sum(map(len, LABELS)))
        self.context = nn.Linear(144, 48)
        self.local = nn.Conv1d(64, 48, 1)
        self.tags = nn.Conv1d(48, len(TAGS), 1)

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(1)
        x = F.silu(self.stem(self.embed(ids).transpose(1, 2))) * mask
        for conv in self.layers:
            x = (x + F.silu(conv(x))) * mask
        weights = self.attend(x).masked_fill(~mask, -1000.0).softmax(2)
        pooled = (weights @ x.transpose(1, 2)).flatten(1)
        summary = self.reduce(torch.cat((pooled, x.amax(2)), 1))
        loc = F.silu(self.local(x) + self.context(summary).unsqueeze(2))
        return (*self.head(summary).split(tuple(map(len, LABELS)), 1), self.tags(loc).transpose(1, 2))

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible verification schema")
        net = cls()
        net.load_state_dict(data["model"])
        return net.eval()

    @torch.inference_mode()
    def infer(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
            return None
        *heads, tags = self(encode([text]))
        votes = [row[0].softmax(-1).max(-1) for row in heads]
        act, target, negative, food, weather, day, period, present = (
            int(v.indices) for v in votes
        )
        if not act:
            return None
        edges = tags[0, 1:-1].softmax(-1).max(-1)
        labels = edges.indices.tolist()
        spans = []
        mask = 0
        contiguous = True
        for i in range(1, len(TAGS)):
            pos = [j for j, t in enumerate(labels) if t == i]
            if not pos:
                continue
            mask |= 1 << (i - 1)
            contiguous &= pos[-1] - pos[0] + 1 == len(pos)
            spans.append((TAGS[i], text[pos[0]:pos[-1]+1]))
        parts = dict(spans)
        valid = (
            contiguous and mask == present
            and bool(food) == ("food" in parts)
            and bool(weather) == ("weather" in parts)
            and bool(day or period) == ("time" in parts)
            and ((FIELDS[target] in parts or (target == 5 and day) or (target == 6 and period))
                 if act >= 3 else True)
        )
        score = min(float(v.values) for v in votes)
        return Frame(
            ACTS[act], FIELDS[target], bool(negative), FOODS[food], weather, DAYS[day], period,
            tuple(spans), float(votes[0].values),
            bool(valid and score >= 0.75 and float(edges.values.min()) >= 0.72),
        )
