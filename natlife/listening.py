"""One-event encoder and evidence attention for listening across an interrupted story.

At inference the readable state is limited to probability vectors and a
duration copied by character offsets. No response strings, raw history,
retrieval prompts or teaching examples are retained here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .quantity_net import WIDTH, Block, code

EFFORT = ("effort", "wait", "hope", "strain")
EVENTS = (
    "replaced",
    "used",
    "excluded",
    "included",
    "stolen",
    "credited",
    "lost",
    "won",
    "stood_up",
    "showed_up",
    "blamed",
    "believed",
    "overload",
    "shared",
    "dismissed",
    "heard",
    "alone",
    "invited",
    "setback",
    "fixed",
)
MOOD = ("hurt", "angry", "sad", "happy", "relieved", "nervous", "guilty")
ASK = ("hear", "idea", "why", "open")
OTHER = ("other", "hold", "cancel", "shift")
CUES = (*OTHER, *EFFORT, *EVENTS, *MOOD, *ASK)
KINDS = (EFFORT, EVENTS, MOOD)
DEPTH = 7
SCHEMA = (CUES, DEPTH, 1)


class ListenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.pos = nn.Linear(6, WIDTH)
        self.blocks = nn.ModuleList(Block(i) for i in (1, 1, 2, 4, 8, 1))
        self.look = nn.Linear(WIDTH, 6)
        self.project = nn.Sequential(
            nn.Linear(WIDTH * 6, 168), nn.SiLU(), nn.LayerNorm(168), nn.Dropout(0.075)
        )
        self.meaning = nn.Linear(168, len(CUES))
        self.local = nn.Linear(WIDTH, WIDTH)
        self.query = nn.Linear(168, WIDTH)
        self.point = nn.Linear(WIDTH, 2)
        self.empty = nn.Linear(168, 2)

    @classmethod
    def start(cls):
        net = cls()
        with torch.no_grad():
            net.words.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
        return net

    def forward(self, ids, numeric):
        mask = ids.ne(0).unsqueeze(-1)
        active = mask.float()
        pos = active.cumsum(1)
        count = active.sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat(
            (numeric, pos / count, 1 - pos / count, pos.eq(1).float(), pos.eq(count).float()), -1
        )
        x = (self.norm(self.words(ids)) + self.pos(coords)) * active
        for layer in self.blocks:
            x = layer(x, active)
        focus = self.look(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        state = self.project((focus @ x).flatten(1))
        addr = self.point(torch.nn.functional.silu(self.local(x) + self.query(state)[:, None]))
        logits = torch.cat((self.empty(state).unsqueeze(1), addr.masked_fill(~mask, -1e4)), 1)
        return self.meaning(state), logits.transpose(1, 2)

    @torch.inference_mode()
    def read(self, texts):
        if not texts:
            return []
        if any(not s or len(s) > 94 for s in texts):
            raise ValueError("expected one short observation")
        scores, ptr = self(*code(texts))
        prob, idx = ptr.softmax(-1).max(-1)
        result = []
        for s, p, ab, v in zip(texts, scores.softmax(-1), idx.tolist(), prob, strict=True):
            a, b = ab
            span = (
                s[a - 1 : b] if 1 <= a <= b <= len(s) and b - a < 12 and float(v.min()) >= 0.82 else ""
            )
            result.append(Clue(tuple(p.tolist()), span))
        return result


class Link(nn.Module):
    """Learn three independent attention distributions over same-day observations.

    A backward recurrence lets a later withdrawal, correction or topic shift
    affect the weight of an earlier item. The null key is trained on missing
    support. The input includes the query and no gold support.
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(len(CUES), 64)
        self.update = nn.GRU(64, 64, batch_first=True)
        self.match = nn.Sequential(nn.Linear(128, 72), nn.SiLU(), nn.Linear(72, 3))
        self.null = nn.Linear(64, 3)
        self.decide = nn.Sequential(nn.Linear(4 * len(CUES), 96), nn.SiLU(), nn.Linear(96, len(ASK) + 1))

    def forward(self, prob):
        z = torch.nn.functional.silu(self.embed(prob))
        ctx, _ = self.update(z.flip(1))
        nodes = ctx.flip(1)
        old = prob[:, :-1]
        energies = self.match(torch.cat((nodes[:, :-1], z[:, :-1]), -1)).masked_fill(
            old.sum(-1, keepdim=True) == 0, -1e4
        )
        positions = torch.cat((self.null(nodes[:, 0])[:, None], energies), dim=1).transpose(1, 2)
        read = positions.softmax(-1)[:, :, 1:] @ old
        return positions, self.decide(torch.cat((prob[:, -1], read.flatten(1)), 1))


@dataclass(frozen=True)
class Clue:
    prob: tuple[float, ...]
    duration: str = ""

    @property
    def mode(self):
        return CUES[max(range(len(CUES)), key=self.prob.__getitem__)]


@dataclass(frozen=True)
class Trace:
    day: int = 0
    rows: tuple[tuple[int, Clue], ...] = ()
    answered: int = 0

    def add(self, day, turn, clue):
        old = () if day != self.day else tuple((n, x) for n, x in self.rows if turn - DEPTH <= n < turn)
        return Trace(day, (*old, (turn, clue))[-DEPTH:], 0)


@dataclass(frozen=True)
class Reply:
    event: str
    request: str
    effort: str
    feeling: str
    duration: str
    refs: tuple[int, ...]
    confidence: float
    selected: tuple[int, ...]

    def report(self):
        return dict(
            event="listening",
            outcome=self.event,
            request=self.request,
            investment=self.effort,
            feeling=self.feeling,
            confidence=self.confidence,
            positions=list(self.selected),
            committed=False,
        )


@dataclass
class Listener:
    reader: ListenEncoder
    link: Link
    voice: object = None

    @classmethod
    def load(cls, name, voice=None):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible listener")
        reader = ListenEncoder()
        reader.load_state_dict(ck["reader"])
        link = Link()
        link.load_state_dict(ck["link"])
        return cls(reader.eval(), link.eval(), voice)

    @torch.inference_mode()
    def decide(self, state, query, turn, day):
        if not state or state.day != day or not state.rows:
            return None
        rows = [(n, x) for n, x in state.rows if turn - DEPTH <= n < turn]
        if not rows:
            return None
        pad = DEPTH - len(rows)
        p = torch.tensor(
            [[[0.0] * len(CUES)] * pad + [list(x.prob) for _, x in rows] + [list(query.prob)]]
        )
        pointers, actions = self.link(p)
        confidence, key = actions[0].softmax(-1).max(0)
        if not int(key) or float(confidence) < 0.78:
            return None
        scores, chosen = pointers[0].softmax(-1).max(-1)
        found = []
        sources = []
        strength = [float(confidence)]
        duration = ""
        for category, k, v in zip(KINDS, chosen.tolist(), scores.tolist(), strict=True):
            if k <= pad or v < 0.72:
                found.append("")
                sources.append(0)
                continue
            n, obs = rows[k - 1 - pad]
            prob = max(obs.prob)
            if obs.mode not in category or prob < 0.67:
                found.append("")
                sources.append(0)
                continue
            if category == EFFORT and obs.mode in ("wait", "effort"):
                duration = obs.duration
            strength.append(min(v, prob))
            found.append(obs.mode)
            sources.append(n)
        effort, event, feeling = found
        if not event:
            return None
        return Reply(
            event,
            ASK[int(key) - 1],
            effort,
            feeling,
            duration,
            tuple(sorted({n for n in sources if n})),
            min(strength),
            tuple(sources),
        )
