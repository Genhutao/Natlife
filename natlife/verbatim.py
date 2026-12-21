"""Learn the scope of an instruction and bind characters to an expiring source.

Quoted payloads are operands, not new observations. Offsets address Python
characters, so copying never splits a Unicode code point or normalizes text.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .timeline import symbols

ACTS = ("ordinary", "span", "target", "last_user", "last_reply", "continuous", "once", "stop", "echo")
BLANK, ALL, NEXT = range(3)
LIMIT = 94


def encode(texts):
    # Uncommon code points share an embedding bucket. Addresses always
    # refer to the original, unmodified code points, not the buckets.
    rows = [
        [next(symbols(c)) if ord(c) <= 65535 else 21768 + ord(c) % 256 for c in text] for text in texts
    ]
    w = max(map(len, rows))
    return torch.tensor([r + [0] * (w - len(r)) for r in rows], dtype=torch.long)


@dataclass(frozen=True)
class Tape:
    day: int = 0
    turn: int = 0
    request: tuple = ()
    answer: tuple = ()
    selected: tuple = ()
    source: int = 0
    mode: int = 0
    enabled: int = 0

    def features(self):
        return [
            float(bool(self.selected)),
            float(bool(self.request)),
            float(bool(self.answer)),
            float(self.mode == ALL),
            float(self.mode == NEXT),
        ]

    def retain(self, day, turn):
        if self.day != day or self.turn != turn - 1:
            return Tape()
        return self

    def record(self, text, reply, day, turn, decision=None):
        # The two last-utterance buffers are exact L1 memory only. They are
        # never saved in a profile or passed to any language model prompt.
        x = tuple(map(ord, text)) if 0 < len(text) <= LIMIT else ()
        y = tuple(map(ord, reply)) if 0 < len(reply) <= 384 else ()
        if decision is None:
            return Tape(day, turn, x, y)
        mode = decision.mode
        is_span = decision.kind in ("span", "target", "echo", "last_user", "last_reply")
        return Tape(
            day,
            turn,
            x,
            y,
            y if is_span else (),
            decision.source if is_span else 0,
            mode,
            (self.enabled or turn) if mode else 0,
        )


@dataclass(frozen=True)
class Literal:
    kind: str
    value: str
    score: float
    source: int
    mode: int
    start: int = -1
    end: int = -1

    def report(self):
        data = dict(
            operation=self.kind,
            confidence=round(self.score, 5),
            source=self.source,
            count=len(self.value),
            mode=self.mode,
        )
        if self.start >= 0:
            data["range"] = [self.start, self.end]
        return data


class Verbatim(nn.Module):
    def __init__(self, alphabet):
        super().__init__()
        self.alphabet = tuple(alphabet)
        self.tok = nn.Embedding(22024, 64, padding_idx=0)
        self.local = nn.Sequential(
            nn.Conv1d(66, 72, 5, padding=2), nn.GELU(), nn.Conv1d(72, 64, 5, padding=2), nn.GELU()
        )
        self.encoder = nn.GRU(64, 48, batch_first=True, bidirectional=True)
        self.read = nn.Linear(96, 3)
        self.context = nn.Sequential(nn.Linear(3 * 96 + 5, 128), nn.GELU(), nn.LayerNorm(128))
        self.classify = nn.Linear(128, len(ACTS))
        self.token = nn.Linear(96, 80)
        self.condition = nn.Linear(128, 80)
        self.bounds = nn.Linear(80, 2)
        self.ack = nn.Sequential(
            nn.Embedding(len(ACTS), 32),
            nn.Linear(32, 96),
            nn.SiLU(),
            nn.Linear(96, 32 * (len(alphabet) + 1)),
        )

    @classmethod
    def load(cls, name="n1_verbatim"):
        data = restore(name)
        if tuple(data["labels"]) != ACTS:
            raise ValueError("incompatible instruction head")
        model = cls(data["alphabet"])
        model.load_state_dict(data["model"])
        return model.eval()

    def forward(self, ids, state):
        mask = ids > 0
        position = mask.float().cumsum(1)
        length = mask.float().sum(1, keepdim=True).clamp_min(1)
        x = torch.cat(
            (
                self.tok(ids),
                (position / length).unsqueeze(-1),
                ((length - position + 1) / length).unsqueeze(-1),
            ),
            dim=2,
        )
        x = self.local((x * mask.unsqueeze(-1)).transpose(1, 2)).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.encoder(packed)
        x, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=ids.shape[1])
        align = self.read(x).masked_fill(~mask.unsqueeze(-1), -1e4).transpose(1, 2).softmax(-1)
        pooled = self.context(torch.cat(((align @ x).flatten(1), state), dim=-1))
        span = self.bounds(F.gelu(self.token(x) + self.condition(pooled)[:, None, :]))
        return self.classify(pooled), span.masked_fill(~mask.unsqueeze(-1), -1e4)

    def announce(self, ids):
        return self.ack(ids).reshape(-1, 32, len(self.alphabet) + 1)

    @torch.inference_mode()
    def decide(self, text, tape, turn):
        cls, span = self(encode([text]), torch.tensor([tape.features()]))
        score, i = cls[0].softmax(-1).max(0)
        kind = ACTS[int(i)]
        if kind == "ordinary" or float(score) < 0.82:
            return None
        source = turn
        mode = ALL if tape.mode == ALL else BLANK
        a = b = -1
        if kind == "span":
            left, right = span[0].softmax(0).unbind(-1)
            p, pos = (left[:, None] * right[None, :]).triu().flatten().max(0)
            if float(p) < 0.58:
                return None
            a, b = divmod(int(pos), len(text))
            b += 1
            value = text[a:b]
            score = min(float(score), float(p.sqrt()))
        elif kind in ("last_user", "last_reply", "target"):
            codes = {"last_user": tape.request, "last_reply": tape.answer, "target": tape.selected}[kind]
            if not codes:
                return None
            value = "".join(map(chr, codes))
            source = tape.source if kind == "target" else tape.turn
        elif kind == "echo":
            if not tape.mode:
                return None
            a, b, value = 0, len(text), text
        else:
            if kind == "stop" and not tape.mode:
                return None
            mode = {"continuous": ALL, "once": NEXT, "stop": BLANK}[kind]
            tokens = self.announce(i.view(1))[0].argmax(-1).tolist()
            if 0 not in tokens:
                return None
            value = "".join(self.alphabet[k - 1] for k in tokens[: tokens.index(0)])
        if not value.strip():
            return None
        return Literal(kind, value, float(score), source, mode, a, b)
