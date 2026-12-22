"""Bounded compressed cue memory. Address retrieval has no knowledge of the question type or answer."""

from typing import NamedTuple

from .experience_rows import Word

MAX_ARCHIVE = 2048
MAX_FETCH = 96
FILTER_SIZE = 1 << 16


class Trace(NamedTuple):
    key: Word
    value: Word
    relation: int
    day: int
    impact: float
    source: int


def footprint(key):
    # Lossy presence bit. A collision can withhold an answer, never manufacture an earlier source.
    slot = 0
    for code in key:
        slot = (slot * 257 + code) % FILTER_SIZE
    return 1 << slot


def update(archive, dropped, trace):
    if len(archive) < MAX_ARCHIVE:
        return (*archive, trace), dropped
    # At saturation lose weak traces first. Age still gates reads in the learned cursor.
    loss = next((i for i, t in enumerate(archive) if t.impact < 0.68), 0)
    lost = archive[loss]
    if lost.relation in (0, 1, 2):
        dropped |= footprint(lost.key)
    return (*archive[:loss], *archive[loss + 1 :], trace), dropped


def fetch(archive, recent, start, *, index=None, live_positions=None):
    # Reuse the inverted index across questions and asynchronous probes.
    if index is None:
        from .cue_index import collect

        by_key = collect((row.key, row) for row in archive)
    else:
        by_key = index.archived
    current = {}
    for key, value in recent:
        current.setdefault(key, []).append(value)
    active = {start}
    visited = set()
    chosen = []
    for _ in range(8):
        if not active:
            break
        children = set()
        for key in sorted(active):
            visited.add(key)
            children.update(current.get(key, ()))
            if index is not None:
                for pos, word in index.live.get(key, ()):
                    children.add(word)
                    if live_positions is not None:
                        live_positions.add(pos)
            history = by_key.get(key, ())
            if len(history) > MAX_FETCH // 2:
                # Retain both sides of conflicts and the strongest event per relation.
                bins = {}
                for rec in history:
                    bins.setdefault(rec.relation, []).append(rec)
                history = sorted(
                    {
                        v
                        for group in bins.values()
                        for v in (group[0], group[-1], max(group, key=lambda t: t.impact))
                    },
                    key=lambda t: t.source,
                )
            for row in history:
                if len(chosen) == MAX_FETCH:
                    # An incomplete neighbourhood cannot establish a temporal ordering.
                    return (), False
                chosen.append(row)
                children.add(row.value)
        active = children - visited
    return tuple(sorted(chosen, key=lambda t: t.source)), True
