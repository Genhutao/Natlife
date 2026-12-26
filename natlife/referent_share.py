"""Small supervised mention encoder and a soft pointer over branch-local food events.

The text network never sees a list of known nouns or speakers. It marks the roles
of input characters. The second network receives only correspondence features,
including negative and missing evidence, and competes against an explicit null.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from .role_goal_plan import VARIANTS, Speller

ROOT = Path(__file__).resolve().parent
NAME = "n1_referent_share"
WIDTH, HASH, CAP = 64, 8192, 8
ACT = ("pass", "stock", "reported", "withdraw", "transfer", "revise", "ask", "give", "name", "split")
TAGS = ("other", "owner", "item", "unit", "reporter", "recipient", "cut")
ORDER = ("any", "first", "last")
COUNT = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1)
READS = ("ask", "give", "name")
EDITS = ("withdraw", "transfer", "revise")
VOICE = (
    (
        "stock",
        "reported",
        "withdraw",
        "transfer",
        "revise",
        "split",
        "clarify",
        "unavailable",
        "mixed",
        "reports",
    ),
    ("plain", "cat", "story"),
    VARIANTS,
)
FORMAT = (ACT, TAGS, ORDER, COUNT, VOICE, WIDTH, HASH, CAP)
SLOT, SECOND = "◇", "◆"


@dataclass(frozen=True)
class Event:
    act: str
    item: str = ""
    owner: str = ""
    unit: str = ""
    reporter: str = ""
    recipient: str = ""
    count: int = 0
    order: str = "any"
    confidence: float = 1.0


@dataclass(frozen=True)
class Row:
    fact: Event
    sources: tuple
    at: float
    active: bool = True
    phase: str = "mentioned"
    last: int = 0

    def live(self, turn, now):
        return 0 <= turn - self.sources[0] < 9 and 0 <= now - self.at < 210


@dataclass(frozen=True)
class Decision:
    row: object
    probability: float
    distribution: tuple


def batch(texts):
    n = max(map(len, texts))
    if not 0 < n <= WIDTH:
        raise ValueError("utterance length outside the share reader")
    return torch.tensor([[1 + ord(c) % HASH for c in s] + [0] * (n - len(s)) for s in texts])


class Mention(nn.Module):
    """Character-level span and speech-act prediction with a shared encoder."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(HASH + 1, 28, padding_idx=0)
        self.register_buffer("counts", torch.zeros(HASH + 1, dtype=torch.long))
        self.conv = nn.ModuleList(
            [
                nn.Conv1d(32, 48, 5, padding=2),
                nn.Conv1d(48, 48, 5, padding=2),
                nn.Conv1d(48, 48, 3, padding=2, dilation=2),
            ]
        )
        self.dropout = nn.Dropout(0.08)
        self.tags = nn.Conv1d(48, len(TAGS), 1)
        self.pool = nn.Conv1d(48, 3, 1)
        self.summary = nn.Sequential(
            nn.Linear(48 * 4, 80),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(80, len(ACT) + len(COUNT) + len(ORDER)),
        )

    def forward(self, x):
        if self.training:
            self.counts.add_(x.flatten().bincount(minlength=HASH + 1))
        else:
            x = x.masked_fill(x.ne(0) & (self.counts[x] < 50), 1)
        mask = x.ne(0)
        p = mask.float().cumsum(1)
        end = p[:, -1:].clamp_min(1)
        pos = torch.stack((p / end, 1 - p / end, p.eq(1), p.eq(end)), -1)
        z = torch.cat((self.embed(x), pos), -1).transpose(1, 2)
        mask = mask[:, None]
        for i, conv in enumerate(self.conv):
            h = self.dropout(nn.functional.silu(conv(z * mask)))
            z = (h if i == 0 else z + h) * mask
        attn = self.pool(z).masked_fill(~mask, -1e4).softmax(2)
        state = torch.cat(((attn @ z.transpose(1, 2)).flatten(1), z.amax(2)), -1)
        return (*self.summary(state).split((len(ACT), len(COUNT), len(ORDER)), 1), self.tags(z))


def features(q, rows):
    """Relation features are invariant to renaming people and objects."""

    def match(v, ref):
        return int(bool(v)) * (1 if ref == v else -1)

    values = []
    for i, row in enumerate(rows):
        r = row.fact
        values.append(
            (
                match(q.owner, r.owner),
                match(q.item, r.item),
                match(q.unit, r.unit),
                match(q.reporter, r.reporter),
                match(q.order if q.order != "any" else "", "first" if i == 0 else ""),
                match(q.order if q.order != "any" else "", "last" if i == len(rows) - 1 else ""),
                int(q.order == "first"),
                int(q.order == "last"),
                int(q.count > 0 and r.count > 0 and q.count > r.count),
                int(q.count < 0),
                int(q.act == "revise"),
                int(q.act == "name"),
                int(q.act in EDITS),
                int(bool(r.reporter)),
                int(row.active),
                int(bool(q.reporter)),
                int(bool(q.unit) and not r.unit),
                int(bool(q.count) and not r.count and q.count > 1),
            )
        )
    return values


class Pointer(nn.Module):
    """Learn when no row is usable and when several rows are equally good."""

    def __init__(self):
        super().__init__()
        self.relation = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 1))
        self.reject = nn.Sequential(nn.Linear(2, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, x, valid):
        logits = self.relation(x).squeeze(-1).masked_fill(~valid, -1e4)
        best = logits.topk(2).values.clamp(-12, 12)
        return torch.cat((logits, self.reject(best)), -1)


def matrix(groups):
    x = [g + [(0,) * 18] * (CAP - len(g)) for g in groups]
    lens = torch.tensor([len(g) for g in groups])
    return torch.tensor(x, dtype=torch.float32), torch.arange(CAP)[None] < lens[:, None]


class Reader:
    def __init__(self, model, pointer, voice=None):
        self.model = model.eval()
        self.pointer = pointer.eval()
        self.voice = voice.eval() if voice is not None else None

    @classmethod
    def load(cls, name=NAME):
        if not name.isidentifier():
            raise ValueError("invalid share checkpoint")
        ck = torch.load(ROOT / "adapters" / (name + ".pt"), weights_only=True, map_location="cpu")
        if ck["format"] != FORMAT:
            raise ValueError("unexpected referent format")
        model, pointer, voice = Mention(), Pointer(), Speller(VOICE, *ck["vocab"])
        for net, key in ((model, "reader"), (pointer, "pointer"), (voice, "voice")):
            net.load_state_dict(ck[key], strict=True)
        return cls(model, pointer, voice)

    @torch.inference_mode()
    def parse(self, texts, threshold=0.90):
        predictions = self.model(batch(texts))
        ap, cp, op, tp = [x.softmax(1).max(1) for x in predictions]
        out = []
        for i, text in enumerate(texts):
            act = ACT[int(ap.indices[i])]
            score = float(ap.values[i])
            if act == "pass" or score < threshold:
                out.append(None)
                continue
            tags = tp.indices[i, : len(text)].tolist()
            if act == "split":
                cuts = [j for j, tag in enumerate(tags) if tag == TAGS.index("cut")]
                out.append(
                    cuts[0]
                    if len(cuts) == 1
                    and 0 < cuts[0] < len(text) - 1
                    and float(tp.values[i, cuts[0]]) > 0.80
                    else None
                )
                continue
            slots = {}
            for j, role in enumerate(TAGS[1:-1], 1):
                positions = [k for k, tag in enumerate(tags) if tag == j]
                if not positions:
                    continue
                start, end = positions[0], positions[-1] + 1
                if end - start != len(positions) or end - start > 14 or not text[start:end].isalnum():
                    score = 0
                    break
                slots[role] = text[start:end]
                score = min(score, float(tp.values[i, start:end].mean()))
            count = COUNT[int(cp.indices[i])]
            order = ORDER[int(op.indices[i])]
            score = min(score, float(cp.values[i]), float(op.values[i]))
            e = Event(act, **slots, count=count, order=order, confidence=score)
            if (
                score < 0.79
                or count < 0
                and act not in READS
                or act in ("stock", "reported")
                and not e.item
                or (act == "reported") != bool(e.reporter)
                and act != "name"
                or (act == "transfer") != bool(e.recipient)
                or act == "revise"
                and not count
            ):
                out.append(None)
            else:
                out.append(e)
        return out

    def read(self, text):
        if not text or len(text) > WIDTH:
            return ()
        value = self.parse([text])[0]
        if isinstance(value, int):
            pieces = self.parse([text[:value], text[value + 1 :]])
            if all(isinstance(x, Event) and x.act in ("stock", "reported") for x in pieces):
                return tuple(pieces)
            return ()
        return (value,) if value else ()

    @torch.inference_mode()
    def point(self, q, rows):
        if len(rows) > CAP:
            raise ValueError("unbounded scene")
        p = self.pointer(*matrix([features(q, rows)]))[0].softmax(0)
        dist = tuple(p[: len(rows)].tolist()) + (float(p[-1]),)
        score, best = p.max(0)
        row = rows[int(best)] if int(best) < len(rows) and float(score) >= 0.90 else None
        # A prediction may not reactivate a withdrawn object, transfer hearsay,
        # or promise an explicitly unsupported quantity.
        if row is not None and (
            not row.active
            or row.fact.reporter
            and q.act != "name"
            or q.act in ("ask", "give")
            and (q.count < 0 or q.count > (row.fact.count or 1))
        ):
            row = None
        return Decision(row, float(score), dist)


def write(reader, rows, event, turn, now):
    """Functional update. All ancestors are preserved without copying whole turns."""
    if event.act in ("stock", "reported"):
        key = (event.item, event.owner, event.reporter)
        keep = tuple(r for r in rows if (r.fact.item, r.fact.owner, r.fact.reporter) != key)
        return (*keep, Row(event, (turn,), now))[-CAP:]
    if event.act not in EDITS:
        return rows
    pick = reader.point(event, rows).row
    if pick is None:
        return rows
    fact = pick.fact
    if event.act == "transfer":
        fact = replace(fact, owner=event.recipient)
    if event.act == "revise":
        fact = replace(fact, count=event.count)
    revised = replace(
        pick,
        fact=fact,
        active=event.act != "withdraw",
        sources=tuple(dict.fromkeys((*pick.sources, turn))),
    )
    return tuple(revised if row is pick else row for row in rows)
