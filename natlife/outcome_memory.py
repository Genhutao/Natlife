"""Mutable-size fast weights associated with the user's own outcomes.

A channel is an action projection and its signed value direction. It contains
no text or reward list. Dates and references are kept for attribution. A
query is scored using only projections with the requested concept, and never
writes. Sparse keys are for matching and integrity, not for generating an answer.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, replace
from hashlib import blake2b

import torch
from torch.nn import functional as F

from .outcome_language import ASPECTS, MAX_LABEL
from .timeline import decode, symbols

CAPACITY = 80
DEPTH = 12
MIN_DAYS = 3
WIDTH = 64
FLOOR = 0.57
DIFFERENCE = 0.28
MAX_GAP = 31


def address(word):
    normalized = unicodedata.normalize("NFKC", word).strip().casefold()
    return blake2b(normalized.encode(), digest_size=16, person=b"N1trial").digest()


def direction(graph, word):
    ids = tuple(symbols(word))
    if not ids or len(ids) > MAX_LABEL or len(word) > MAX_LABEL:
        raise ValueError("action outside capacity")
    vec = graph.embedding[list(ids)]
    if vec.shape != (len(ids), WIDTH) or not vec.isfinite().all() or (vec.norm(dim=-1) < 0.99).any():
        raise ValueError("invalid action direction")
    return F.normalize(vec.flatten(), dim=0).reshape_as(vec)


@dataclass(frozen=True)
class Outcome:
    context: bytes
    option: bytes
    aspect: int
    matrix: torch.Tensor
    history: tuple[tuple[int, int, int], ...]  # day, user observation, optional proposal
    contested: bool
    dispute: int = 0
    dispute_via: int = 0

    @property
    def key(self):
        return self.context, self.option, self.aspect

    @property
    def day(self):
        return self.history[-1][0]

    @property
    def turn(self):
        return self.history[-1][1]

    def value(self):
        content, signed = self.matrix
        return (F.normalize(content.flatten(), dim=0) * signed.flatten()).sum()

    def emit(self, graph):
        content = self.matrix[0]
        if not content.any():
            return ""
        chars = tuple(int(i) for i in (content @ graph.embedding.T).argmax(-1))
        try:
            word = decode(chars)
            ideal = direction(graph, word)
        except (UnicodeError, ValueError):
            return ""
        if self.option != address(word) or ideal.shape != content.shape:
            return ""
        return (
            word if float(F.cosine_similarity(ideal.flatten(), content.flatten(), dim=0)) > 0.99 else ""
        )

    def sources(self):
        return tuple(
            sorted(
                {
                    n
                    for _, turn, via in self.history
                    for n in (via, turn, self.dispute_via, self.dispute)
                    if n
                }
            )
        )


@dataclass(frozen=True)
class Proposal:
    context: bytes
    option: bytes
    aspect: int
    day: int
    turn: int
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Experience:
    rows: tuple[Outcome, ...] = ()
    proposal: Proposal | None = None

    def parameters(self):
        return sum(row.matrix.numel() for row in self.rows)

    def clear(self):
        return replace(self, proposal=None)

    def find(self, key):
        return next((row for row in self.rows if row.key == key), None)

    def recent(self, day, turn):
        p = self.proposal
        if not p or day != p.day or not 0 < turn - p.turn <= 2:
            return None
        return p

    def packed(self):
        # Current attention is deliberately excluded from persistent profiles.
        return [
            (*x.key, x.matrix.detach().clone(), x.history, x.contested, x.dispute, x.dispute_via)
            for x in self.rows
        ]

    @classmethod
    def unpack(cls, data, day, turn):
        if not isinstance(data, (tuple, list)) or len(data) > CAPACITY:
            raise ValueError("bad outcome count")
        seen = set()
        rows = []
        for record in data:
            if type(record) != tuple or len(record) != 8:
                raise ValueError("bad outcome entry")
            key, option, aspect, matrix, hist, contested, dispute, dispute_via = record
            if (
                not all(type(k) == bytes and len(k) == 16 for k in (key, option))
                or type(aspect) != int
                or not 0 <= aspect < len(ASPECTS)
                or type(contested) != bool
                or (key, option, aspect) in seen
            ):
                raise ValueError("bad outcome address")
            seen.add((key, option, aspect))
            if (
                not torch.is_tensor(matrix)
                or matrix.dtype != torch.float32
                or matrix.ndim != 3
                or not 0 < matrix.size(1) <= MAX_LABEL
                or matrix.size(0) != 2
                or matrix.size(2) != WIDTH
                or not matrix.isfinite().all()
                or float(matrix[0].norm()) < 0.0001
                or float(matrix[0].norm()) > 1.001
                or float(matrix[1].norm()) > 1.001
            ):
                raise ValueError("bad trial parameters")
            if type(hist) != tuple or not 1 <= len(hist) <= DEPTH:
                raise ValueError("bad trial support")
            last = previous = 0
            for record_ in hist:
                if type(record_) != tuple or len(record_) != 3 or any(type(k) != int for k in record_):
                    raise ValueError("bad trial provenance")
                d, t, p = record_
                if (
                    not last < d <= day
                    or not previous < t <= turn
                    or not 0 <= p < t
                    or (p and t - p > 2)
                ):
                    raise ValueError("trial chronology")
                last, previous = d, t
            if type(dispute) != int or dispute and not (contested and previous < dispute <= turn):
                raise ValueError("bad dispute")
            if (
                type(dispute_via) != int
                or dispute_via
                and not (previous < dispute_via < dispute and dispute - dispute_via <= 2)
            ):
                raise ValueError("bad dispute reference")
            rows.append(
                Outcome(key, option, aspect, matrix.clone(), hist, contested, dispute, dispute_via)
            )
        return cls(tuple(rows))


def elapsed(row, day, turn):
    delta = day - row.day
    load = turn - row.turn - 1
    if min(delta, load) < 0:
        raise ValueError("noncausal trial lookup")
    return torch.tensor([delta, load], dtype=torch.float32).unbind()


def fresh(row, day):
    return day - row.day <= MAX_GAP if len(row.history) < MIN_DAYS else True


@torch.inference_mode()
def observe(net, graph, memory, event, turn, day):
    if not event.valid() or event.action not in ("observe", "feedback") or min(turn, day) < 1:
        raise ValueError("unsupported trial")
    p = memory.recent(day, turn) if event.action == "feedback" else None
    if event.action == "feedback" and not p:
        return memory, None, "unbound"
    if p:
        prior = memory.find((p.context, p.option, p.aspect))
        if prior is None:
            return memory, None, "unbound"
        context = p.context
        method = prior.emit(graph)
    else:
        context = address(event.context)
        method = event.strategy
    if not method or len(tuple(symbols(method))) > MAX_LABEL:
        return memory, None, "unbound"
    aspect = ASPECTS.index(event.aspect)
    option = address(method)
    key = context, option, aspect
    existing = memory.find(key)
    if existing and day - existing.day > MAX_GAP:
        existing = None
    vec = direction(graph, method)
    value = torch.tensor(1.0 if event.reward == "good" else -1.0)
    ref = (day, turn, p.turn if p else 0)
    if existing:
        age, burden = elapsed(existing, day, turn)
        prev = existing.value()
        if day == existing.day:
            # Repetitions never add support. A same-day counterexample blocks
            # endorsement instead of letting the user vote repeatedly.
            if float(prev * value) < 0 and not existing.contested:
                changed = replace(existing, contested=True, dispute=turn, dispute_via=ref[2])
                return (
                    Experience(tuple(changed if x is existing else x for x in memory.rows)),
                    changed,
                    "conflict",
                )
            return memory.clear(), existing, "duplicate"
        hist = existing.history
    else:
        prev = age = burden = torch.zeros(())
        hist = ()
    quality = torch.tensor(0.72 * min(event.confidence, event.alignment))
    after, pred, rate = net(prev, age, burden, value, quality)
    if not torch.stack((after, pred, rate)).isfinite().all():
        raise ValueError("nonfinite trial")
    # Residual update on the concept projection. The second matrix carries
    # the signed utility in that same normalized direction.
    old = torch.zeros_like(vec) if existing is None else existing.matrix[0]
    if old.shape != vec.shape:
        return memory, None, "unbound"
    content = old + rate * (vec - old)
    parameters = torch.stack((content, vec * after))
    conflict = bool(float(pred * value) < -0.28 and float(after * value) < 0.3)
    row = Outcome(context, option, aspect, parameters, (*hist, ref)[-DEPTH:], conflict)
    if row.emit(graph) != method:
        return memory, None, "unbound"
    # Keep inactive rows immutable so undo, concurrent readers and forks can share them.
    rest = tuple(r for r in memory.rows if r.key != key and fresh(r, day))
    return (
        Experience((*rest, row)[-CAPACITY:]),
        row,
        ("conflict" if conflict else "learned" if len(row.history) >= MIN_DAYS else "trial"),
    )


@dataclass(frozen=True)
class Vote:
    row: Outcome
    value: float


@dataclass(frozen=True)
class Verdict:
    status: str
    votes: tuple[Vote, ...] = ()
    word: str = ""

    def sources(self):
        return tuple(sorted(set(s for v in self.votes for s in v.row.sources())))


@torch.inference_mode()
def decide(net, graph, memory, event, turn, day, *, without=""):
    if not event.valid() or event.action not in ("compare", "recommend"):
        raise ValueError("invalid advice request")
    cue = address(event.context)
    options = {address(x) for x in (event.strategy, event.alternative) if x}
    idx = ASPECTS.index(event.aspect)
    rows = [
        row
        for row in memory.rows
        if row.context == cue
        and row.aspect == idx
        and (not options or row.option in options)
        and fresh(row, day)
    ]
    if without == "cue" or not rows:
        return Verdict("unknown")
    return rank(net, graph, rows, len(options), turn, day, without=without)


@torch.inference_mode()
def rank(net, graph, rows, expected, turn, day, *, without=""):
    if not rows:
        return Verdict("unknown")
    scores = []
    for row in rows:
        gap, load = elapsed(row, day, turn)
        z = row.value() if without != "weights" else torch.zeros(())
        utility = float(net.predict(z, gap, load))
        if not -1.001 <= utility <= 1.001:
            raise ValueError("invalid utility")
        scores.append(Vote(row, utility))
    scores.sort(key=lambda s: -s.value)
    if not expected:
        # A single observation cannot displace established options. Within
        # established options keep contradictory evidence until adjudication,
        # just as for an explicit comparison. Otherwise a generic follow-up
        # could silently endorse the runner-up and lose the contrary source.
        established = [s for s in scores if len(s.row.history) >= MIN_DAYS]
        if established:
            scores = established
    votes = tuple(scores[:2])
    if any(v.row.contested for v in votes):
        return Verdict("conflict", votes)
    if expected and expected != len(votes):
        return Verdict("incomplete", votes)
    if any(len(v.row.history) < MIN_DAYS for v in votes):
        return Verdict("early", votes)
    if votes[0].value < FLOOR:
        return Verdict("weak", votes)
    if len(votes) > 1 and votes[0].value - votes[1].value < DIFFERENCE:
        return Verdict("close", votes)
    word = votes[0].row.emit(graph)
    if without == "content" or not word:
        return Verdict("weak", votes)
    return Verdict("recommend", votes, word)
