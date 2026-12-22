"""Local N1 scene reading. Intent, obstacle, feeling and three neural copy addresses."""

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .verbatim import encode

INTENT = (
    "pass",
    "cast",
    "scene",
    "alter",
    "help",
    "purpose",
    "grant",
    "deny",
    "next",
    "line",
    "emotion",
    "stop",
    "reset",
)
OBSTACLE = ("none", "locked", "dark", "water", "lost", "heavy", "high", "torn", "injury")
AFFECT = ("none", "uneasy", "hope", "anger", "relief", "sad", "steady")
FIELDS = ("goal", "object", "peer")
GROUPS = (INTENT, OBSTACLE, AFFECT)
LABELS = (*GROUPS, FIELDS)
ROLES = ("cat", "knight", "villain", "named")


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.conv = nn.Conv1d(64, 128, 3, padding=d, dilation=d)
        self.drop = nn.Dropout(0.04)

    def forward(self, x, valid):
        z = self.conv((self.norm(x) * valid).transpose(1, 2)).transpose(1, 2)
        if z.device.type == "privateuseone":
            # DirectML has no native GLU. Keep both branches and their product on device.
            value, gate = z.chunk(2, dim=-1)
            update = value * gate.sigmoid()
        else:
            update = F.glu(z, -1)
        return (x + self.drop(update)) * valid


class Scene(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Embedding(22024, 64, padding_idx=0)
        self.norm = nn.LayerNorm(64)
        self.offset = nn.Linear(4, 64)
        self.local = nn.ModuleList(Block(d) for d in (1, 1, 2, 4, 8, 2))
        self.weight = nn.Linear(64, 6)
        self.event = nn.Sequential(
            nn.Linear(6 * 64, 192), nn.SiLU(), nn.LayerNorm(192), nn.Dropout(0.06)
        )
        self.intents = nn.Linear(192, sum(map(len, GROUPS)))
        self.question = nn.Linear(192, 64)
        self.binding = nn.Linear(64, 64)
        self.spans = nn.Linear(64, 6)
        self.null = nn.Linear(192, 6)

    @classmethod
    def warm(cls):
        model = cls()
        with torch.no_grad():
            model.lookup.weight.copy_(restore("n1_polarity")["model"]["tok_emb.weight"])
        return model

    @classmethod
    def load(cls, name):
        data = restore(name)
        if data["labels"] != LABELS:
            raise ValueError("incompatible role goals")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        n = valid.float().sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        x = (self.norm(self.lookup(ids)) + self.offset(coords)) * valid.float()
        for layer in self.local:
            x = layer(x, valid.float())
        att = self.weight(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        e = self.event((att @ x).flatten(1))
        scores = self.intents(e).split(tuple(map(len, GROUPS)), -1)
        pointers = self.spans(F.gelu(self.binding(x) + self.question(e)[:, None])).masked_fill(
            ~valid, -1e4
        )
        return (*scores, torch.cat((self.null(e)[:, None], pointers), 1).transpose(1, 2))

    @torch.inference_mode()
    def stable(self, text, intent):
        """How often is the event unchanged after hiding one input symbol?"""
        width = min(24, len(text))
        if not width:
            return False
        ids = encode([text]).repeat(width, 1)
        columns = torch.linspace(0, len(text) - 1, width).round().long()
        ids[torch.arange(width), columns] = 1
        votes = self(ids)[0].argmax(-1).eq(INTENT.index(intent))
        return int(votes.sum()) * 5 >= width * 4

    @torch.inference_mode()
    def parse(self, texts):
        preds = [o.softmax(-1).max(-1) for o in self(encode(texts))]
        rows = []
        for j, text in enumerate(texts):
            intents = tuple(
                labels[int(pred.indices[j])] for labels, pred in zip(GROUPS, preds[:3], strict=True)
            )
            bounds = preds[-1].indices[j].tolist()
            slots = []
            covered = set()
            for start, end in zip(bounds[::2], bounds[1::2], strict=True):
                if start == end == 0:
                    slots.append("")
                elif 1 <= start <= end <= len(text) and not covered.intersection(range(start, end + 1)):
                    slots.append(text[start - 1 : end])
                    covered.update(range(start, end + 1))
                else:
                    break
            rows.append((*intents, tuple(slots), min(float(z.values[j].min()) for z in preds)))
        return rows
