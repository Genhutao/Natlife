"""Current-turn speech acts and evidence scope. No conversation state or training data.

A recurrent character encoder predicts the shape of the admitted region, two
transition pointers and an act for each position. Decoding uses model outputs
only. Offsets are Unicode code points in the unmodified input, [start, end).
An admitted report preserves its attribution. Only the downstream readers
can decide which evidence, if any, that report supports.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from torch import nn

NAME = "utterance_scope"
ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "adapters" / (NAME + ".pt")
CONTRASTS = ROOT / "adapters" / (NAME + "_v2.pt")
LIMIT = 384
ACTS = ("material", "assertion", "report", "interaction")
SHAPES = ("none", "whole", "prefix", "suffix", "middle", "edges")
SCHEMA = (1, ACTS, SHAPES, LIMIT)
WIDTH = 40


@dataclass(frozen=True, slots=True)
class Span:
    kind: str
    start: int
    end: int
    confidence: float
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Scope:
    kind: str
    confidence: float
    spans: tuple[Span, ...] = ()

    @property
    def text(self):
        return "。".join(s.text for s in self.spans)

    def report(self):
        """Compact telemetry with no raw text or model activations."""
        return dict(
            kind=self.kind,
            confidence=round(self.confidence, 5),
            spans=[
                dict(kind=s.kind, start=s.start, end=s.end, confidence=round(s.confidence, 5))
                for s in self.spans
            ],
        )


class Directions(nn.Module):
    """Reverse only valid positions so batch padding cannot influence a prediction."""

    def __init__(self, size):
        super().__init__()
        self.left = nn.LSTM(size, WIDTH, batch_first=True)
        self.right = nn.LSTM(size, WIDTH, batch_first=True)

    def forward(self, x, rev, valid):
        left = self.left(x)[0]
        right = self.right(x.gather(1, rev.expand_as(x)))[0]
        return torch.cat((left, right.gather(1, rev.expand_as(right))), -1) * valid


class ScopeNet(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.ids = {c: i + 2 for i, c in enumerate(vocab)}
        self.embed = nn.Embedding(len(vocab) + 2, WIDTH, padding_idx=0)
        self.first = Directions(WIDTH + 4)
        self.second = Directions(2 * WIDTH)
        self.drop = nn.Dropout(0.10)
        self.norm = nn.LayerNorm(2 * WIDTH)
        self.act = nn.Linear(2 * WIDTH, len(ACTS))
        self.pool = nn.Linear(2 * WIDTH, 4)
        self.shape = nn.Sequential(
            nn.Linear(8 * WIDTH, 96), nn.SiLU(), nn.LayerNorm(96),
            nn.Dropout(0.1), nn.Linear(96, len(SHAPES)),
        )
        self.boundary = nn.Sequential(
            nn.Linear(4 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 2)
        )

    def encode(self, texts):
        size = max(map(len, texts))
        return torch.tensor([
            [self.ids.get(c, 1) for c in text] + [0] * (size - len(text)) for text in texts
        ], dtype=torch.long)

    def forward(self, ids):
        live = ids.ne(0)
        valid = live.unsqueeze(-1)
        n = live.sum(1, keepdim=True)
        col = torch.arange(ids.shape[1], device=ids.device)[None, :]
        rev = (n - 1 - col).clamp_min(0).unsqueeze(-1)
        pos = torch.stack(((col + 1) / n, (n - col) / n, (col == 0).expand_as(ids), col + 1 == n), -1)
        x = torch.cat((self.drop(self.embed(ids)), pos), -1)
        x = self.first(x, rev, valid)
        x = self.norm(x + self.second(self.drop(x), rev, valid))
        pool = self.pool(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        shape = self.shape((pool @ x).flatten(1))
        # Gap i lies between positions i and i+1. Channel 0 enters, channel 1 leaves.
        gaps = self.boundary(torch.cat((x[:, :-1], x[:, 1:]), -1))
        return shape, self.act(x), gaps.masked_fill(~valid[:, 1:], -1e4)


def _regions(shape, n, enter, leave):
    if shape == "whole":
        return ((0, n),)
    if shape == "prefix":
        return ((0, leave),)
    if shape == "suffix":
        return ((enter, n),)
    if shape == "middle" and enter < leave:
        return ((enter, leave),)
    if shape == "edges" and leave < enter:
        return ((0, leave), (enter, n))
    return ()


def _decode(text, route, acts, gaps):
    n = len(text)
    prob, shape_id = route.softmax(-1).max(0)
    shape = SHAPES[int(shape_id)]
    confidence = float(prob)
    if shape == "none":
        return Scope("material", confidence)
    enter = leave = 0
    if shape != "whole":
        if n < 2:
            return Scope("material", 0.0)
        scores, positions = gaps[:n-1].softmax(0).max(0)
        enter, leave = (positions + 1).tolist()
        if shape != "prefix":
            confidence = min(confidence, float(scores[0]))
        if shape != "suffix":
            confidence = min(confidence, float(scores[1]))
    parts = []
    for start, end in _regions(shape, n, enter, leave):
        p, k = acts[start:end].softmax(-1).mean(0).max(0)
        if int(k) == 0:
            continue
        parts.append(Span(ACTS[int(k)], start, end, min(confidence, float(p)), text[start:end]))
    if not parts:
        return Scope("material", 0.0)
    kind = parts[0].kind if shape == "whole" else "mixed"
    return Scope(kind, min(s.confidence for s in parts), tuple(parts))


class UtteranceScope:
    def __init__(self, model, digest=""):
        self.model = model.eval()
        self.sha256 = digest

    @classmethod
    def load(cls, path=NAME, *, expected_sha256=None):
        """Read a trusted local state dict. Optionally verify the exact bytes before loading."""
        if path == NAME:
            path = CHECKPOINT
        elif path == NAME + "_v2":
            path = CONTRASTS
        payload = Path(path).read_bytes()
        digest = sha256(payload).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("utterance scope checkpoint digest mismatch")
        data = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible utterance scope checkpoint")
        with torch.random.fork_rng(devices=[]):
            model = ScopeNet(data["vocab"])
        model.load_state_dict(data["model"])
        return cls(model, digest)

    def read(self, text: str) -> Scope:
        return self.read_many([text])[0]

    @torch.inference_mode()
    def read_many(self, texts) -> list[Scope]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("read_many expects separate utterances")
        texts = list(texts)
        if any(not isinstance(s, str) for s in texts):
            raise TypeError("only raw strings may be read")
        # Never split or truncate an oversize utterance. The missing context
        # might be the only indication that its contents are hypothetical.
        output = [Scope("material", 0.0) for _ in texts]
        ids = [i for i, s in enumerate(texts) if 0 < len(s) <= LIMIT and s.strip()]
        for j in range(0, len(ids), 32):
            batch = ids[j:j+32]
            routes, acts, gaps = self.model(self.model.encode([texts[i] for i in batch]))
            for k, i in enumerate(batch):
                output[i] = _decode(texts[i], routes[k], acts[k], gaps[k])
        return output


@lru_cache(maxsize=1)
def _default():
    return UtteranceScope.load()


def read(text: str) -> Scope:
    return _default().read(text)

