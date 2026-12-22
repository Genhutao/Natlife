"""Character-level source attribution for one event.

No question, prompt, synthetic generator or domain lexicon is involved at
inference. All offsets are zero-based and half-open in the caller's string.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "adapters" / "statement_source.pt"
STATUS = ("none", "belief", "hearsay", "hypothetical", "verified", "correction", "fact", "rejected")
SLOTS = ("holder", "subject", "agent")
ROLES = ("source", *SLOTS, "place")
TAGS = ("outside", "pop", "clear", *(f"{b}-{k}" for k in ROLES for b in ("B", "I")))
BEGIN = {role: TAGS.index("B-" + role) for role in ROLES}
WIDTH = 56
KEY = 24
FORMAT = 1


@dataclass(frozen=True, slots=True)
class Span:
    text: str
    start: int
    end: int
    confidence: float


@dataclass(frozen=True, slots=True)
class Claim:
    status: str
    holder: Span | None
    subject: Span | None
    place: Span
    chain: tuple[Span, ...]
    confidence: float
    agent: Span | None = None


@dataclass(frozen=True, slots=True)
class Statement:
    chain: tuple[Span, ...]
    claims: tuple[Claim, ...]
    confidence: float


def _char(c):
    n = ord(c)
    return n - 0x4E00 + 3 if 0x4E00 <= n < 0xA000 else 21000 + n % 3072


def encode(texts):
    width = max(map(len, texts)) + 2
    rows = []
    for s in texts:
        rows.append([1, *map(_char, s), 2] + [0] * (width - len(s) - 2))
    return torch.tensor(rows, dtype=torch.long)


class Context(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.local = nn.Conv1d(WIDTH, WIDTH * 2, 3, dilation=dilation, padding=dilation)
        self.dropout = nn.Dropout(0.05)

    def forward(self, h, valid):
        z = self.local((self.norm(h) * valid).transpose(1, 2)).transpose(1, 2)
        return (h + self.dropout(F.glu(z, dim=-1))) * valid


class SourceNet(nn.Module):
    """A translation-equivariant encoder, a scope tagger and three pointer heads."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(24072, WIDTH, padding_idx=0)
        nn.init.normal_(self.tokens.weight, std=0.045)
        self.context = nn.ModuleList(Context(d) for d in (1, 1, 2, 4, 8, 4, 2, 1))
        self.final = nn.LayerNorm(WIDTH)
        self.tags = nn.Linear(WIDTH, len(TAGS))
        self.status = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, len(STATUS)))
        self.key = nn.Linear(WIDTH, len(SLOTS) * KEY)
        self.query = nn.Linear(WIDTH, len(SLOTS) * KEY)
        self.null = nn.Linear(WIDTH, len(SLOTS))
        self.relative = nn.Sequential(nn.Linear(3, 20), nn.SiLU(), nn.Linear(20, len(SLOTS)))

    def forward(self, ids):
        valid = (ids != 0).unsqueeze(-1)
        h = self.tokens(ids) * valid
        for layer in self.context:
            h = layer(h, valid)
        h = self.final(h)
        return h, self.tags(h), self.status(h)

    def pointers(self, h, ids, batch, start):
        """Each address competes with a null slot. Distance has no hard upper bound."""
        a = h[batch, start]
        q = self.query(a).view(-1, len(SLOTS), KEY)
        k = self.key(h).view(*ids.shape, len(SLOTS), KEY)
        score = (k[batch] * q[:, None]).sum(-1) / KEY**0.5
        delta = (torch.arange(ids.shape[1])[None] - start[:, None]).float()
        features = torch.stack((delta.sign(), delta.abs().log1p(), (delta / 16).tanh()), -1)
        score = score + self.relative(features)
        score = score.masked_fill((ids[batch] < 3).unsqueeze(-1), -1e4)
        return torch.cat((self.null(a)[:, None], score[:, 1:]), dim=1)


def _extract(text, tags, confidence):
    """Decode neural BIO and scope actions without inspecting punctuation or words."""
    stacks, spans = {}, {k: {} for k in ROLES}
    stack = []
    roles = {index: k for k, index in BEGIN.items()}
    i = 1
    while i <= len(text):
        token = tags[i]
        if token == 1 and stack:
            stack.pop()
        elif token == 2:
            stack.clear()
        if token not in roles:
            i += 1
            continue
        role = roles[token]
        j = i + 1
        while j <= len(text) and tags[j] == token + 1:
            j += 1
        span = Span(text[i-1:j-1], i - 1, j - 1, sum(confidence[i:j]) / (j - i))
        spans[role][i] = span
        if role == "source":
            stack.append(span)
        elif role == "place":
            stacks[i] = tuple(stack)
        i = j
    return spans, stacks


class StatementReader:
    def __init__(self, model, *, threshold=0.48):
        self.model = model.eval()
        self.threshold = threshold

    @classmethod
    def load(cls, path=CHECKPOINT):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != FORMAT or data["status"] != STATUS or data["tags"] != TAGS:
            raise ValueError("incompatible statement reader")
        net = SourceNet()
        net.load_state_dict(data["model"])
        return cls(net, threshold=data["threshold"])

    def parse(self, text: str) -> Statement:
        return self.parse_many([text])[0]

    @torch.inference_mode()
    def parse_many(self, texts) -> list[Statement]:
        if isinstance(texts, (str, bytes)):
            raise TypeError("parse_many expects separate event strings")
        texts = list(texts)
        if not all(isinstance(s, str) for s in texts):
            raise TypeError("only raw strings may be parsed")
        if not texts:
            return []
        ids = encode(texts)
        h, tags, status = self.model(ids)
        conf, idx = tags.softmax(-1).max(-1)
        events = [
            _extract(s, t, p) for s, t, p in zip(texts, idx.tolist(), conf.tolist(), strict=True)
        ]
        frames = [[] for _ in texts]
        anchors = [(b, i) for b, (spans, _) in enumerate(events) for i in spans["place"]]
        # Bound transient pairwise allocations for long streams with many events.
        for at in range(0, len(anchors), 32):
            group = anchors[at:at+32]
            batch, start = torch.tensor(group, dtype=torch.long).T
            pointers = self.model.pointers(h, ids, batch, start)
            probabilities, labels = status[batch, start].softmax(-1).max(-1)
            for k, (b, i) in enumerate(group):
                label = STATUS[int(labels[k])]
                if label == "none":
                    continue
                spans, chains = events[b]
                place = spans["place"][i]
                values = {}
                scores = [float(probabilities[k]), place.confidence]
                for j, role in enumerate(SLOTS):
                    choices = [0, *spans[role]]
                    prob, pos = pointers[k, choices, j].softmax(0).max(0)
                    chosen = spans[role].get(choices[int(pos)])
                    values[role] = chosen
                    scores.append(float(prob))
                    if chosen:
                        scores.append(chosen.confidence)
                chain = chains[i]
                if chain:
                    scores.append(min(s.confidence for s in chain))
                certainty = min(scores)
                if certainty >= self.threshold:
                    frames[b].append(Claim(
                        label, values["holder"], values["subject"], place,
                        chain, certainty, values["agent"],
                    ))
        output = []
        for row in frames:
            sources = tuple(dict.fromkeys(s for c in row for s in c.chain))
            output.append(Statement(sources, tuple(row), min((c.confidence for c in row), default=0.0)))
        return output


@lru_cache(maxsize=1)
def _default():
    return StatementReader.load()


def parse(text: str) -> Statement:
    return _default().parse(text)

