"""Small learned event and pointer heads. Only current Unicode input is encoded."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .quantity_net import WIDTH, Block

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "adapters" / "episode_graph_v1.pt"
OPS = (
    "skip",
    "place",
    "inside",
    "give",
    "held",
    "deny",
    "relay",
    "where",
    "holder",
    "container",
    "actor",
    "content",
    "why_evidence",
)
QUERIES = frozenset(("where", "holder", "container", "actor", "content", "why_evidence"))
REFS = ("name", "person", "thing", "site")
SLOTS = ("subject", "target", "actor")
SCHEMA = (OPS, REFS, SLOTS)
LIMIT = 48


@dataclass(frozen=True)
class Reading:
    operation: str
    subject: str
    target: str
    actor: str
    refs: tuple[str, str, str]
    confidence: float


class Reader(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.ids = {c: i + 2 for i, c in enumerate(vocab)}
        self.embed = nn.Embedding(len(vocab) + 2, WIDTH, padding_idx=0)
        self.position = nn.Linear(4, WIDTH)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 2, 4, 1))
        self.pool = nn.Linear(WIDTH, 4)
        self.compress = nn.Sequential(
            nn.Linear(WIDTH * 4, 128), nn.SiLU(), nn.LayerNorm(128), nn.Dropout(0.07)
        )
        self.event = nn.Linear(128, len(OPS))
        self.local = nn.Linear(WIDTH, WIDTH)
        self.context = nn.Linear(128, WIDTH)
        self.boundary = nn.Linear(WIDTH, 6)
        self.absent = nn.Linear(128, 6)
        self.reference = nn.Linear(WIDTH, len(REFS))

    def encode(self, texts):
        width = max(map(len, texts))
        return torch.tensor([[self.ids.get(c, 1) for c in s] + [0] * (width - len(s)) for s in texts])

    def forward(self, ids, starts=None):
        valid = ids.ne(0)
        mask = valid.unsqueeze(-1)
        rank = valid.float().cumsum(1)
        size = valid.sum(1, keepdim=True).float().clamp_min(1)
        pos = torch.stack((rank / size, 1 - (rank - 1) / size, rank.eq(1), rank.eq(size)), -1)
        x = (self.embed(ids) + self.position(pos)) * mask
        for block in self.blocks:
            x = block(x, mask)
        att = self.pool(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        event = self.compress((att @ x).flatten(1))
        local = F.gelu(self.local(x) + self.context(event).unsqueeze(1))
        ptr = torch.cat((self.absent(event)[:, None], self.boundary(local).masked_fill(~mask, -1e4)), 1)
        if starts is None:
            starts = ptr[:, :, ::2].argmax(1)
        heads = (starts - 1).clamp_min(0).unsqueeze(-1).expand(-1, -1, WIDTH)
        return self.event(event), ptr.transpose(1, 2), self.reference(x.gather(1, heads))

    @torch.inference_mode()
    def read(self, text):
        if not text or len(text) > LIMIT:
            return None
        event, pointer, refs = self(self.encode((text,)))
        posterior = event[0].softmax(-1)
        prob, label = posterior.max(-1)
        op = OPS[int(label)]
        # Containment entails location. Support for the broader spatial edge
        # includes both alternatives, while an explicit container query
        # still requires the narrower inside relation on its own.
        if op == "place":
            prob = prob + posterior[OPS.index("inside")]
        if op == "skip":
            return None
        p, ends = pointer[0].softmax(-1).max(-1)
        r, kinds = refs[0].softmax(-1).max(-1)
        spans, roles, occupied = [], [], set()
        confidence = min(float(prob), float(p.min()))
        for i, (a, b) in enumerate(ends.view(3, 2).tolist()):
            if a == b == 0:
                spans.append("")
                roles.append("name")
            elif 1 <= a <= b <= len(text):
                if any(i in occupied for i in range(a, b + 1)):
                    return None
                occupied.update(range(a, b + 1))
                spans.append(text[a - 1 : b])
                roles.append(REFS[int(kinds[i])])
                confidence = min(confidence, float(r[i]))
            else:
                return None
        if op == "why_evidence":
            if any(spans):
                return None
        elif op == "relay":
            if spans[0] or not spans[1]:
                return None
            roles[0] = "thing"
        elif not spans[0]:
            return None
        if op in QUERIES:
            if spans[2] or (op != "actor" and spans[1]):
                return None
        elif not spans[1]:
            return None
        return Reading(op, *spans, tuple(roles), confidence)
