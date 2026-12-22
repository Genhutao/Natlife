"""N1 event head. Each call reads only the current input and predicts independent typed spans."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .verbatim import encode

OPS = (
    "none",
    "set",
    "plus",
    "minus",
    "times",
    "split",
    "send",
    "receive",
    "ask",
    "note",
    "recall",
    "unknown",
)
MODES = ("event", "hypothesis", "calculation")
FORMS = ("normal", "digits", "chinese", "equation", "store")
SLOTS = ("a", "b", "item", "owner", "other", "unit", "note")
SCHEMA = (OPS, MODES, FORMS, SLOTS)
CN = "零一二三四五六七八九"
NUMBERS = frozenset(CN + "两十百千〇")
WIDTH = 64


def code(texts):
    # Preserve Unicode coordinates exactly. Character class is independent of
    # magnitude. This avoids allocating a separate representation per integer.
    numeric = [[(c.isdecimal(), c in NUMBERS) for c in text] for text in texts]
    ids = encode(["".join("5" if c.isdecimal() else c for c in text) for text in texts])
    zeros = [(False, False)] * ids.shape[1]
    marks = torch.tensor([seq + zeros[len(seq) :] for seq in numeric], dtype=torch.float32)
    return ids, marks


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.local = nn.Conv1d(WIDTH, WIDTH * 2, 3, padding=d, dilation=d)
        self.drop = nn.Dropout(0.035)

    def forward(self, x, mask):
        z = self.local((self.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
        if z.device.type == "privateuseone":
            # DirectML has no native GLU. Keep both branches and their product on device.
            value, gate = z.chunk(2, dim=-1)
            update = value * gate.sigmoid()
        else:
            update = F.glu(z, -1)
        return (x + self.drop(update)) * mask


class QuantityReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.pos = nn.Linear(6, WIDTH)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 2, 4, 8, 2))
        self.pool = nn.Linear(WIDTH, 6)
        self.compress = nn.Sequential(
            nn.Linear(WIDTH * 6, 192), nn.SiLU(), nn.LayerNorm(192), nn.Dropout(0.08)
        )
        self.intent = nn.Linear(192, sum(map(len, SCHEMA[:3])))
        self.query = nn.Linear(192, WIDTH)
        self.token = nn.Linear(WIDTH, WIDTH)
        self.slot = nn.Linear(WIDTH, len(SLOTS) * 2)
        self.null = nn.Linear(192, len(SLOTS) * 2)

    @classmethod
    def warm(cls):
        net = cls()
        with torch.no_grad():
            net.emb.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
        return net

    @classmethod
    def load(cls, name="n1_quantity"):
        d = restore(name)
        if d["schema"] != SCHEMA:
            raise ValueError("incompatible quantity schema")
        net = cls()
        net.load_state_dict(d["model"])
        return net.eval()

    def forward(self, ids, num):
        valid = ids.ne(0)
        mask = valid.unsqueeze(-1)
        rank = valid.float().cumsum(1)
        size = valid.float().sum(1, keepdim=True).clamp_min(1)
        pos = torch.stack(
            (rank / size, (size - rank + 1) / size, rank.eq(1).float(), rank.eq(size).float()), -1
        )
        h = (self.norm(self.emb(ids)) + self.pos(torch.cat((num, pos), -1))) * mask.float()
        for b in self.blocks:
            h = b(h, mask.float())
        att = self.pool(h).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        event = self.compress((att @ h).flatten(1))
        groups = self.intent(event).split(tuple(map(len, SCHEMA[:3])), -1)
        slots = self.slot(F.gelu(self.token(h) + self.query(event).unsqueeze(1)))
        ptr = torch.cat((self.null(event).unsqueeze(1), slots.masked_fill(~mask, -1e4)), 1)
        return (*groups, ptr.transpose(1, 2))


class Event(NamedTuple):
    op: str
    mode: str
    form: str
    fields: tuple
    probability: float
    alignment: float


@torch.inference_mode()
def read(net, texts):
    if not texts:
        return []
    groups = net(*code(texts))
    probs, labels = zip(*(g.softmax(-1).max(-1) for g in groups), strict=True)
    replies = []
    for i, t in enumerate(texts):
        op, mode, form = (s[int(l[i])] for s, l in zip(SCHEMA[:3], labels[:3], strict=True))
        offsets = labels[-1][i].tolist()
        fields = []
        used = set()
        for start, end in zip(offsets[::2], offsets[1::2], strict=True):
            if start == end == 0:
                fields.append("")
                continue
            span = set(range(start, end + 1))
            if not 1 <= start <= end <= len(t) or used & span:
                break
            fields.append(t[start - 1 : end])
            used.update(span)
        if len(fields) != len(SLOTS):
            replies.append(None)
            continue
        replies.append(
            Event(
                op,
                mode,
                form,
                tuple(fields),
                min(float(p[i]) for p in probs[:3]),
                float(probs[-1][i].min()),
            )
        )
    return replies
