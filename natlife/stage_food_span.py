"""Learned object span extraction for an in-scene food mention."""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .verbatim import encode

NAME = "n1_food_span_a"
SCHEMA = ("food-span", 48, 1)


@dataclass(frozen=True)
class FoodSpan:
    text: str
    start: int
    end: int
    confidence: float


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8193, 48, padding_idx=0)
        self.pos = nn.Linear(4, 48)
        self.convs = nn.ModuleList(nn.Conv1d(48, 48, 3, padding=d, dilation=d)
                                   for d in (1, 1, 2, 4))
        self.norm = nn.LayerNorm(48)
        self.attention = nn.Linear(48, 4)
        self.read = nn.Sequential(nn.Linear(48 * 5, 96), nn.SiLU(), nn.LayerNorm(96))
        self.start = nn.Linear(48, 1)
        self.end = nn.Linear(48, 1)
        self.null = nn.Linear(96, 1)

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        length = valid.float().sum(1, keepdim=True).clamp_min(1)
        rank = valid.float().cumsum(1)
        features = torch.cat((rank / length, 1 - rank / length, rank.eq(1).float(),
                              rank.eq(length).float()), -1)
        x = (self.embed(torch.where(ids.ne(0), ids % 8192 + 1, 0)) + self.pos(features)) * valid
        for conv in self.convs:
            local = F.silu(conv(x.transpose(1, 2)).transpose(1, 2))
            x = (x + local) * valid
        x = self.norm(x)
        att = self.attention(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        h = self.read(torch.cat(((att @ x).flatten(1), x.masked_fill(~valid, -1e4).amax(1)), -1))
        return (
            torch.cat((self.null(h).unsqueeze(1), self.start(x)), 1).squeeze(-1),
            torch.cat((self.null(h).unsqueeze(1), self.end(x)), 1).squeeze(-1),
        )


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("unexpected food span checkpoint")
        model = cls()
        model.encoder.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def scan(self, text):
        if not isinstance(text, str) or not 0 < len(text) <= 94:
            return None
        start, end = self.encoder(encode([text]))
        start_p, start_i = start[0].softmax(-1).max(-1)
        end_p, end_i = end[0].softmax(-1).max(-1)
        a, b = int(start_i), int(end_i)
        score = min(float(start_p), float(end_p))
        if a == 0 or b == 0 or a > b or b - a > 10 or score < 0.90:
            return None
        if b > len(text):
            return None
        span = text[a - 1:b]
        if not span.isalnum():
            return None
        return FoodSpan(span, a, b, score)
