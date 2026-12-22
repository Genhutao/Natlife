"""Bounded event memory. The input contract is plain text, including at training time."""

import heapq
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path

import torch
from torch import nn


CHECKPOINT = Path(__file__).resolve().parent / "adapters" / "event_salience.pt"
MEMORY = 16
BUDGET = 5
WIDTH = 40
CHARS = 4096
PAIRS = 8192
FORMAT = 1


def _text(s):
    if not isinstance(s, str):
        raise TypeError("each event and question must be a string")
    return "".join(s.lower().split())


def _grams(s):
    chars = list(map(ord, _text(s)))
    return [c % CHARS for c in chars] + [
        CHARS + (a * 107 + b) % PAIRS for a, b in zip(chars, chars[1:])
    ]


def _pack(strings):
    ids, starts = [], []
    for s in strings:
        starts.append(len(ids))
        ids.extend(_grams(s))
    starts.append(len(ids))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(starts, dtype=torch.long)


def _chunks(s, n):
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _links(lines, questions, common):
    """Lexical reachability, with shorter and frequent shared strings downweighted.

    One node per *retained* event. Question history provides extra starting nodes.
    Neither the original row numbers nor the number of discarded rows is a feature.
    """
    lines = [_text(s) for s in lines]
    latest = _text(questions[-1])
    past = [_text(s) for s in questions[:-1]]
    neighbors = [{} for _ in lines]
    features = [[] for _ in lines]
    for n in (2, 3, 4):
        now = _chunks(latest, n)
        then = set().union(*(_chunks(q, n) for q in past))
        events = [_chunks(s, n) for s in lines]
        for i, row in enumerate(events):
            for q in (now, then):
                matches = row & q
                features[i].extend((
                    min(1.0, len(matches) / 3),
                    max((common.get(g, 1.0) for g in matches), default=0.0),
                ))
            for j in range(i):
                matches = row & events[j]
                if matches:
                    weight = (n + 1) / 5 * max(common.get(g, 1.0) for g in matches)
                    if weight > neighbors[i].get(j, 0):
                        neighbors[i][j] = neighbors[j][i] = weight
    signal = [max(f[5], f[7], f[9], f[11]) for f in features]
    for _ in range(3):
        signal = [
            max(signal[i], max((min(signal[j], w) for j, w in adj.items()), default=0.0))
            for i, adj in enumerate(neighbors)
        ]
        for f, s in zip(features, signal, strict=True):
            f.append(s)
    return features


class EventNet(nn.Module):
    """Shared hashed character encoder with separate admission and read heads."""

    def __init__(self):
        super().__init__()
        self.words = nn.EmbeddingBag(CHARS + PAIRS, WIDTH, mode="sum", include_last_offset=True)
        nn.init.normal_(self.words.weight, std=0.15)
        self.admission = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 1))
        self.line = nn.Linear(WIDTH, WIDTH)
        self.ask = nn.Linear(WIDTH, WIDTH)
        self.read = nn.Sequential(
            nn.Linear(4 * WIDTH + 15, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def encode(self, ids, starts):
        scale = starts.diff().float().clamp_min(1).sqrt().unsqueeze(-1)
        return self.words(ids, starts) / scale

    def scores(self, events, latest, prior, links):
        e = self.line(events).unsqueeze(1)
        q = self.ask(latest).unsqueeze(2)
        h = self.ask(prior).unsqueeze(2)
        e, q, h = torch.broadcast_tensors(e, q, h)
        return self.read(torch.cat((e, q, e * q, e * h, links * 3), -1)).squeeze(-1)


@dataclass(frozen=True)
class EventMemory:
    # Only these snippets survive a streaming read. IDs refer to the caller's original order.
    indices: tuple[int, ...]
    lines: tuple[str, ...]


class EventSelector:
    format_version = FORMAT

    def __init__(self, net, common, threshold=0.35):
        self.net = net.eval()
        self.common = common
        self.threshold = threshold

    @classmethod
    def load(cls, path=CHECKPOINT):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["format"] != cls.format_version:
            raise ValueError("unsupported event selector format")
        net = EventNet()
        net.load_state_dict(data["weights"])
        return cls(net, data["common"], data["threshold"])

    @torch.inference_mode()
    def remember(self, lines) -> EventMemory:
        """Single pass, keeping up to MEMORY rows plus a transient encoding block."""
        if isinstance(lines, (str, bytes)):
            raise TypeError("lines must be an iterable of event strings")
        stream = iter(enumerate(lines))
        heap = []
        while block := list(islice(stream, 128)):
            encoded = self.net.encode(*_pack(s for _, s in block))
            logits = self.net.admission(encoded).flatten().tolist()
            for (i, s), value in zip(block, logits, strict=True):
                if not s.strip():
                    continue
                if len(heap) < MEMORY:
                    heapq.heappush(heap, (value, -i, s))
                elif value > heap[0][0]:
                    heapq.heapreplace(heap, (value, -i, s))
        ordered = sorted((-j, s) for _, j, s in heap)
        return EventMemory(tuple(i for i, _ in ordered), tuple(s for _, s in ordered))

    def _features(self, lines, questions):
        return _links(lines, questions, self.common)

    @torch.inference_mode()
    def recall(self, memory: EventMemory, questions, *, budget=BUDGET) -> list[int]:
        """Answer a new question using the same bounded memory and the prefix up to now."""
        if isinstance(questions, (str, bytes)):
            raise TypeError("pass a sequence of question strings, with the latest last")
        questions = tuple(questions)
        if not questions or not _text(questions[-1]):
            raise ValueError("a current question is required")
        if not isinstance(budget, int) or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        if not memory.lines or not budget:
            return []
        features = self._features(memory.lines, questions)
        vectors = self.net.encode(*_pack((*memory.lines, questions[-1], " ".join(questions[:-1]))))
        logits = self.net.scores(
            vectors[None, :-2], vectors[None, -2:-1], vectors[None, -1:],
            torch.tensor(features)[None, None],
        )
        p = logits.sigmoid().flatten().tolist()
        return self._choose(memory.indices, p, budget)

    def _choose(self, indices, p, budget):
        ranked = sorted(range(len(p)), key=lambda i: -p[i])[:budget]
        return sorted(indices[i] for i in ranked if p[i] >= self.threshold)

    def select(self, lines, questions, *, budget=BUDGET) -> list[int]:
        return self.recall(self.remember(lines), questions, budget=budget)


@lru_cache(maxsize=1)
def _default():
    return EventSelector.load()


def select(lines, questions, *, budget=BUDGET) -> list[int]:
    """Chronological, zero-based evidence indices. Only the checkpoint is cached."""
    return _default().select(lines, questions, budget=budget)
