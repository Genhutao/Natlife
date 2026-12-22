"""Local event reader for competing commitments about a single attribute.

An event is read once. No string rewriting, retrieval prompts or past text are
inputs to this network. Spans point to the original code point positions.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .quantity_net import WIDTH, Block, code

ACTIONS = (
    "skip",
    "ask",
    "basis",
    "assumed",
    "source",
    "missing",
    "deny",
    "withdraw",
    "statement",
    "verified",
    "corrected",
    "conditional",
    "report",
    "guess",
    "test",
)
RELATIONS = ("implicit", "birthday", "date", "time", "price", "venue", "colour", "name", "length")
PERSON = ("implicit", "individual", "user", "agent")
SLOTS = ("subject", "value", "speaker")
SCHEMA = (ACTIONS, RELATIONS, PERSON, SLOTS)
FACT = ("statement", "verified", "corrected")
POSSIBLE = ("conditional", "report", "guess")
QUERIES = ("ask", "basis", "assumed", "source", "test")
STORED = (*FACT, *POSSIBLE, "deny", "withdraw")
TOPICS = ("implicit", "生日", "日期", "时间", "价格", "地点", "颜色", "名字", "时长")
MIN_INTENT = 0.83
MIN_BINDING = 0.55


@dataclass(frozen=True)
class Claim:
    action: str
    relation: str
    person: str
    subject: str = ""
    value: str = ""
    speaker: str = ""
    confidence: float = 1.0
    binding: float = 1.0

    @property
    def key(self):
        return (self.person, self.subject, self.relation)

    @property
    def usable(self):
        if self.action == "skip" or self.confidence < MIN_INTENT or self.binding < MIN_BINDING:
            return False
        if (self.person == "individual") != bool(self.subject):
            return False
        if self.action in (*FACT, *POSSIBLE, "test", "deny") and not self.value:
            return False
        return True


class ClaimReader(nn.Module):
    def __init__(self, labels=SCHEMA[:3]):
        super().__init__()
        self.outputs = tuple(map(len, labels))
        self.emb = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.position = nn.Linear(6, WIDTH)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 1, 2, 4, 8, 1))
        self.pool = nn.Linear(WIDTH, 7)
        self.event = nn.Sequential(
            nn.Linear(7 * WIDTH, 192), nn.SiLU(), nn.LayerNorm(192), nn.Dropout(0.08)
        )
        self.decide = nn.Linear(192, sum(self.outputs))
        self.local = nn.Linear(WIDTH, WIDTH)
        self.global_ = nn.Linear(192, WIDTH)
        self.find = nn.Linear(WIDTH, 2 * len(SLOTS))
        self.null = nn.Linear(192, 2 * len(SLOTS))

    @classmethod
    def start(cls):
        net = cls()
        with torch.no_grad():
            net.emb.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
        return net

    @classmethod
    def load(cls, name="n1_claims"):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("wrong claim schema")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    def forward(self, ids, numerals):
        live = ids.ne(0)
        mask = live.unsqueeze(-1).float()
        rank = live.float().cumsum(1)
        length = live.float().sum(1, keepdim=True).clamp_min(1)
        coord = torch.stack(
            (rank / length, (length - rank + 1) / length, rank.eq(1).float(), rank.eq(length).float()),
            -1,
        )
        x = (self.norm(self.emb(ids)) + self.position(torch.cat((numerals, coord), -1))) * mask
        for block in self.blocks:
            x = block(x, mask)
        focus = self.pool(x).masked_fill(~live.unsqueeze(-1), -1e4).transpose(1, 2).softmax(-1)
        frame = self.event((focus @ x).flatten(1))
        scores = self.decide(frame).split(self.outputs, -1)
        ptr = self.find(F.gelu(self.local(x) + self.global_(frame)[:, None]))
        ptr = torch.cat((self.null(frame).unsqueeze(1), ptr.masked_fill(~live.unsqueeze(-1), -1e4)), 1)
        return (*scores, ptr.transpose(1, 2))

    @torch.inference_mode()
    def parse(self, texts):
        if not texts:
            return []
        if any(not line or len(line) > 94 for line in texts):
            raise ValueError("expected a short current utterance")
        out = self(*code(texts))
        probs, ids = zip(*(q.softmax(-1).max(-1) for q in out), strict=True)
        rows = []
        for i, text in enumerate(texts):
            act, rel, who = (items[int(y[i])] for items, y in zip(SCHEMA[:3], ids[:3], strict=True))
            marks = ids[-1][i].tolist()
            fields = []
            used = set()
            for a, b in zip(marks[::2], marks[1::2], strict=True):
                if a == b == 0:
                    fields.append("")
                    continue
                span = set(range(a, b + 1))
                if not 1 <= a <= b <= len(text) or used & span or b - a >= 30:
                    break
                used.update(span)
                fields.append(text[a - 1 : b])
            if len(fields) != len(SLOTS):
                rows.append(Claim("skip", "implicit", "implicit", confidence=0.0, binding=0.0))
            else:
                rows.append(
                    Claim(
                        act,
                        rel,
                        who,
                        *fields,
                        min(float(v[i]) for v in probs[:3]),
                        float(probs[-1][i].min()),
                    )
                )
        return rows
