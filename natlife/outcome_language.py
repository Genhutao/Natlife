"""Experience reader. One event, no transcript, no access to the learned utilities."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .quantity_net import WIDTH, Block
from .verbatim import encode

ACTIONS = ("other", "observe", "compare", "recommend", "feedback", "basis")
# General evaluation and independent aspects of the same attempt.
ASPECTS = ("overall", "time", "effort", "mood")
REWARDS = ("none", "good", "bad")
FIELDS = ("context", "strategy", "alternative")
SCHEMA = (ACTIONS, ASPECTS, REWARDS, FIELDS)
MAX_TEXT = 94
MAX_LABEL = 20


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.pos = nn.Linear(4, WIDTH)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 2, 4, 8, 2, 1))
        self.pool = nn.Linear(WIDTH, 6)
        self.state = nn.Sequential(
            nn.Linear(WIDTH * 6, 192), nn.SiLU(), nn.LayerNorm(192), nn.Dropout(0.06)
        )
        self.op = nn.Linear(192, sum(map(len, SCHEMA[:3])))
        self.query = nn.Linear(192, WIDTH)
        self.token = nn.Linear(WIDTH, WIDTH)
        self.ptr = nn.Linear(WIDTH, len(FIELDS) * 2)
        self.null = nn.Linear(192, len(FIELDS) * 2)

    @classmethod
    def warm(cls):
        n = cls()
        with torch.no_grad():
            n.emb.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
        return n

    @classmethod
    def load(cls, name="n1_outcome"):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible experience reader")
        n = cls()
        n.load_state_dict(data["model"])
        return n.eval()

    def forward(self, ids):
        valid = ids.ne(0)
        rank = valid.float().cumsum(1)
        size = valid.float().sum(1, keepdim=True).clamp_min(1)
        marks = torch.stack((rank / size, (size - rank + 1) / size, rank.eq(1), rank.eq(size)), dim=-1)
        mask = valid.unsqueeze(-1)
        h = (self.norm(self.emb(ids)) + self.pos(marks)) * mask
        for block in self.blocks:
            h = block(h, mask.float())
        pool = self.pool(h).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        intent = self.state((pool @ h).flatten(1))
        heads = self.op(intent).split(tuple(map(len, SCHEMA[:3])), -1)
        spans = self.ptr(F.gelu(self.token(h) + self.query(intent).unsqueeze(1))).masked_fill(
            ~mask, -1e4
        )
        pos = torch.cat((self.null(intent).unsqueeze(1), spans), dim=1)
        return (*heads, pos.transpose(1, 2))


@dataclass(frozen=True)
class Event:
    action: str
    aspect: str
    reward: str
    context: str = ""
    strategy: str = ""
    alternative: str = ""
    confidence: float = 1.0
    alignment: float = 1.0

    def valid(self):
        if (
            not self.action in ACTIONS
            or self.action == "other"
            or self.aspect not in ASPECTS
            or self.reward not in REWARDS
        ):
            return False
        if not 0 <= self.confidence <= 1 or not 0 <= self.alignment <= 1:
            return False
        if (self.reward != "none") != (self.action in ("feedback", "observe")):
            return False
        need = {"feedback": 0, "basis": 0, "observe": 2, "compare": 3, "recommend": 1}[self.action]
        fields = (self.context, self.strategy, self.alternative)
        return (
            all(0 < len(x.strip()) <= MAX_LABEL and x == x.strip() for x in fields[:need])
            and not any(fields[need:])
            and len(set(fields[:need])) == need
        )


def decode(text, indices):
    fields = []
    seen = set()
    for a, b in zip(indices[::2], indices[1::2], strict=True):
        if a == b == 0:
            fields.append("")
            continue
        if not 1 <= a <= b <= len(text) or b - a >= MAX_LABEL or seen.intersection(range(a, b + 1)):
            return None
        seen.update(range(a, b + 1))
        fields.append(text[a - 1 : b])
    return tuple(fields) if len(fields) == len(FIELDS) else None


@torch.inference_mode()
def parse(net, texts, *, confidence=0.89, span=0.65):
    active = [i for i, t in enumerate(texts) if 0 < len(t) <= MAX_TEXT]
    result = [None] * len(texts)
    if not active:
        return result
    logits = net(encode([texts[i] for i in active]))
    maxima = [x.softmax(-1).max(-1) for x in logits]
    for j, i in enumerate(active):
        score = min(float(m.values[j]) for m in maxima[:-1])
        align = float(maxima[-1].values[j].min())
        if not score >= confidence or not align >= span:
            continue
        labels = [axis[int(m.indices[j])] for m, axis in zip(maxima[:-1], SCHEMA[:3], strict=True)]
        fields = decode(texts[i], maxima[-1].indices[j].tolist())
        if fields:
            event = Event(*labels, *fields, score, align)
            if event.valid():
                result[i] = event
    return result
