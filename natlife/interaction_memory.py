"""Per-role numerical fast weights, with one provisional update per date.

The timestamped witnesses support inspection only. Replacing their turn ids
does not change prediction. No historical message or prompt is consulted.
"""

from dataclasses import dataclass, replace

import torch

from .dialogue_state import ROLES
from .interaction_synapses import WIDTH

HORIZON = 45
LIMIT = 12


@dataclass(frozen=True)
class Leaning:
    choice: str = "unknown"
    confidence: float = 0.0
    refs: tuple = ()
    days: int = 0


@dataclass(frozen=True)
class Column:
    role: str
    weights: torch.Tensor
    settled: int
    marks: tuple
    recent: int
    vote: int | None
    sources: tuple

    @torch.inference_mode()
    def through(self, net):
        """Close the last observation day once. A split verdict supplies no gradient."""
        if self.vote is None:
            return self.weights, self.marks
        gap = self.recent - self.settled
        w = net.revise(self.weights, torch.tensor([gap]), torch.tensor([self.vote]))
        support = self.marks
        if self.vote:
            support = (*support, (self.recent, *self.sources))[-LIMIT:]
        return w, support

    def commit(self, net, day, feedback, refs):
        if day < self.recent or refs[0] <= self.sources[-1]:
            raise ValueError("feedback out of sequence")
        if day == self.recent:
            if self.vote is None:
                raise ValueError("closed feedback day")
            # Conflicting feedback on the same date cancels the day's
            # provisional gradient. Repetition cannot outvote disagreement.
            return replace(self, vote=feedback if feedback == self.vote else 0, sources=refs)
        weights, marks = self.through(net)
        return Column(self.role, weights, self.recent, marks, day, feedback, refs)

    def read(self, net, day):
        if day < self.recent or day - self.recent >= HORIZON:
            return Leaning()
        if day == self.recent:
            w, asof, marks = self.weights, self.settled, self.marks
        else:
            w, marks = self.through(net)
            asof = self.recent
        choice, p = net.decision(w, day - asof)
        marks = tuple(m for m in marks if day - m[0] < HORIZON)
        if (
            p < 0.94
            or len(marks) < 3
            or (day == self.recent and self.vote != ({"direct": -1, "play": 1}.get(choice)))
        ):
            choice = "unknown"
        refs = tuple(t for _, a, b in marks for t in (a, b)) if choice != "unknown" else ()
        return Leaning(choice, p, refs, len(marks))


def valid_mark(mark, day, turn):
    return (
        type(mark) is tuple
        and len(mark) == 3
        and all(type(x) is int for x in mark)
        and 0 < mark[0] <= day
        and 0 < mark[1] < mark[2] <= turn
    )


@dataclass(frozen=True)
class Interaction:
    columns: tuple = ()

    def advance(self, day):
        if any(day < c.recent for c in self.columns):
            raise ValueError("day reversal")
        return Interaction(tuple(c for c in self.columns if day - c.recent < HORIZON))

    def consolidate(self, net, day):
        """Materialize the numeric update before persistence. Remove the signed vote."""
        rows = []
        for c in self.advance(day).columns:
            if day > c.recent and c.vote is not None:
                weights, marks = c.through(net)
                c = replace(c, weights=weights, marks=marks, settled=c.recent, vote=None)
            marks = tuple(m for m in c.marks if day - m[0] < HORIZON)
            if marks or c.vote is not None:
                rows.append(replace(c, marks=marks))
        return Interaction(tuple(rows))

    def observe(self, net, role, day, request, turn, feedback):
        if (
            role not in ROLES
            or type(feedback) is not int
            or feedback not in (-1, 1)
            or not valid_mark((day, request, turn), day, turn)
        ):
            raise ValueError("unbound preference")
        refs = request, turn
        if any(c.sources[-1] >= request for c in self.columns):
            raise ValueError("duplicate or outdated evidence")
        active = self.consolidate(net, day).columns
        old = next((c for c in active if c.role == role), None)
        if old is None:
            new = Column(role, torch.zeros(1, 2, WIDTH), day, (), day, feedback, refs)
        else:
            new = old.commit(net, day, feedback, refs)
        return Interaction((*[c for c in active if c.role != role], new))

    def read(self, net, role, day):
        c = next((c for c in self.columns if c.role == role), None)
        return c.read(net, day) if c else Leaning()

    def packed(self):
        return tuple(
            (c.role, c.weights.clone(), c.settled, c.marks, c.recent, c.vote, c.sources)
            for c in self.columns
        )

    @classmethod
    def unpack(cls, data, day, turn):
        if type(data) is not tuple or len(data) > len(ROLES):
            raise ValueError("interaction length")
        rows = []
        seen = set()
        for raw in data:
            if type(raw) is not tuple or len(raw) != 7:
                raise ValueError("invalid column")
            role, w, settled, marks, recent, vote, sources = raw
            if (
                role not in ROLES
                or role in seen
                or type(settled) is not int
                or type(recent) is not int
                or not 0 < settled <= recent <= day
                or not isinstance(w, torch.Tensor)
                or w.shape != (1, 2, WIDTH)
                or w.dtype != torch.float32
                or w.layout != torch.strided
                or not torch.isfinite(w).all()
                or w.abs().max() > 1
                or (w[:, 1] < 0).any()
                or type(marks) is not tuple
                or len(marks) > LIMIT
                or type(sources) is not tuple
                or (vote is not None and (type(vote) is not int or vote not in (-1, 0, 1)))
                or (vote is None and (settled != recent or day <= recent))
                or not valid_mark((recent, *sources), day, turn)
                or any(not valid_mark(m, settled, turn) for m in marks)
                or any(
                    (m[0] >= recent or m[2] >= sources[0])
                    and not (vote is None and m == (recent, *sources))
                    for m in marks
                )
                or any(a[0] >= b[0] or a[2] >= b[1] for a, b in zip(marks, marks[1:]))
            ):
                raise ValueError("invalid interaction weights or witnesses")
            seen.add(role)
            rows.append(Column(role, w.clone(), settled, marks, recent, vote, sources))
        return cls(tuple(rows)).advance(day)
