"""Lazy associative search over the currently activated question.

Opening an address exposes a posting list of numeric row ids. Every exact
match must be in *each* intact posting list that has been opened. Their
intersection bounds what still needs checking. An inaccessible entrance
yields no ids and supplies no such bound. No answer, token or support field
of an unopened row is passed into the controller.

The immutable cursor is owned by the live conversation, never by a profile.
"""

from dataclasses import dataclass, field

import torch

from .refocus import decide
from .occasion_bank import retention_floor


@dataclass(frozen=True)
class Cursor:
    turn: int
    day: int
    target: str
    addresses: tuple
    visits: tuple = ()
    probes: tuple = ()
    seen: tuple = ()
    remainder: tuple | None = None
    origin: object = field(default=None, compare=False, repr=False)

    @property
    def count(self):
        return len(self.probes)


def begin(state, focus):
    return Cursor(
        state.turn, state.day, focus.target, tuple(c.address for c in focus.anchors), origin=state.rows
    )


def choice(bank, cursor, counts):
    n = len(counts)
    order = tuple(k for k, _ in cursor.addresses)
    priority = torch.tensor(
        [
            min(0.99, 0.92 / (1 + 0.09 * size) + 0.06 * (k == "day"))
            for k, size in zip(order, counts, strict=True)
        ]
    )
    # The network selects among untried directions. After trying them all,
    # it can spend another batch on the remaining intersection.
    tried = torch.tensor([k in cursor.probes for k in order])
    if cursor.remainder == ():
        tried.fill_(True)
    elif cursor.remainder and bool(tried.all()):
        active = {k for k, n in zip(cursor.probes, cursor.visits, strict=True) if n}
        tried = torch.tensor([k not in active for k in order])
    if cursor.seen:
        sim = torch.tensor([s for i, s, q, first in cursor.seen])
        quality = torch.tensor([q for i, s, q, first in cursor.seen])
        visible = torch.ones(len(sim), dtype=torch.bool)
    else:
        sim = torch.zeros(1, n)
        quality = torch.zeros(1)
        visible = torch.zeros(1, dtype=torch.bool)
    return decide(bank.control, torch.ones(n, dtype=torch.bool), priority, tried, sim, quality, visible)


def visit(bank, state, focus, cursor, k, batch, mask):
    name, key = cursor.addresses[k]
    ids = () if name in mask else state.postings.get((name, key), ())
    rem = cursor.remainder
    if ids:
        if rem is None:
            # Only numeric metadata for the newly opened list enters the
            # retention head. Payloads stay inactive until their visit.
            rows = [state.rows[i] for i in ids]
            merits = bank.retained(rows, state.day, state.turn)
            floor = retention_floor(focus)
            rem = tuple(
                i
                for _, i in sorted(
                    (
                        (score * e.reliability, i)
                        for i, e, score in zip(ids, rows, merits, strict=True)
                        if score >= floor
                    ),
                    reverse=True,
                )
            )
        else:
            allowed = set(ids)
            rem = tuple(i for i in rem if i in allowed)
    selected = rem[:batch] if rem and ids else ()
    if selected:
        rem = rem[len(selected) :]
    reads = []
    for i in selected:
        row = state.rows[i]
        # Compare independently with every original question direction.
        values = {c.field: c for c in row.indexed}
        scores = tuple(
            0.0 if a.field not in values else 1.0 if float(a.key @ values[a.field].key) > 0.975 else -1.0
            for a in focus.anchors
        )
        reads.append((i, scores, float(focus.target in values), cursor.count + 1))
    return Cursor(
        cursor.turn,
        cursor.day,
        cursor.target,
        cursor.addresses,
        (*cursor.visits, len(selected)),
        (*cursor.probes, name),
        (*cursor.seen, *reads),
        rem,
        cursor.origin,
    )


@torch.inference_mode()
def walk(bank, state, focus, *, cursor=None, mask=(), batch=3, budget=12):
    from .occasion_bank import Outcome

    if batch < 1 or budget < 0 or focus.habit:
        raise ValueError("invalid walk parameters")
    start = begin(state, focus)
    if not start.addresses:
        return Outcome("missing", focus.target), None
    if cursor is None:
        cursor = start
    elif start.origin is not cursor.origin or (start.turn, start.day, start.target, start.addresses) != (
        cursor.turn,
        cursor.day,
        cursor.target,
        cursor.addresses,
    ):
        raise ValueError("cannot reuse a cursor for another question")
    # Cardinality only, even when a membership probe will be unavailable.
    counts = tuple(len(state.postings.get(a, ())) for a in start.addresses)
    for step in range(budget + 1):
        decision = choice(bank, cursor, counts)
        if decision.action != "probe":
            break
        if step == budget:
            return Outcome("budget", focus.target, probes=cursor.probes, visits=cursor.visits), cursor
        cursor = visit(bank, state, focus, cursor, decision.cue, batch, mask)
    winner = cursor.seen[decision.row] if decision.action == "answer" else None
    exact = tuple(i for i, s, q, _ in cursor.seen if q > 0.75 and all(v > 0.85 for v in s))
    final = decision.action
    if winner and any(a.field.endswith("_family") for a in focus.anchors):
        # A second matching event without the requested detail still competes.
        if any(q <= 0.75 and all(v > 0.85 for v in s) for i, s, q, _ in cursor.seen):
            final = "unverified"
    if winner and cursor.remainder:
        # The neural controller cannot certify uniqueness with a live competitor.
        final = "unverified"
    return bank.conclude(
        state,
        focus,
        final,
        winner[0] if winner else None,
        cursor.probes,
        cursor.visits,
        winner[3] if winner else 0,
        exact,
        decision.certainty,
    ), None
