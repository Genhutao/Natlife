"""Independent occurrence dates with multiple simultaneous contexts.

A later observation of the same value on the same day should not silently
erase an earlier *different* situation. Each fitted projection still receives
at most one observation per day. Extra projections only retain a distinct
conditioned sequence of witnesses, under the existing shared 96-row cap.
"""

from collections import defaultdict
from itertools import combinations

import torch

from .occasion_bank import Cell, Outcome, fingerprint
from .occasion_habits import Pattern, distill, episode, independent, ready, salience
from .occasion_model import WORDS


def address(pattern):
    return pattern.field, fingerprint(pattern.direction[0])


def sequences(series):
    """Keep a global sequence and nonredundant alternatives lost in the daily merge."""
    group = tuple(series)
    primary = independent(group)
    if not ready(primary):
        return
    yield primary
    selected = {w.turn for w in primary}
    # Every qualifying condition can already be checked within the first
    # pattern unless the date reduction suppressed an alternative witness.
    if len(selected) == len(group):
        return
    # Only materialize alternatives still absent after the less specific
    # groupings. This includes crossed conditions (e.g. the same person
    # with two venues and a second person at the first venue each day).
    # The 12-date bound applies per sequence. A run of unrelated dates
    # cannot demote a rarer condition before its own witnesses expire.
    remaining = {w.turn for w in group if w.conditions}
    conditions = {w.turn: tuple(sorted(k for k, _ in w.conditions)) for w in group}
    for order in range(1, 1 + max(map(len, conditions.values()), default=0)):
        missing = remaining - selected
        if not missing:
            break
        lost = {path for turn in missing for path in combinations(conditions[turn], order)}
        paths = defaultdict(list)
        for w in group:
            for key in combinations(conditions[w.turn], order):
                if key in lost:
                    paths[key].append(w)
        for key in sorted(paths):
            support = independent(paths[key])
            ids = {w.turn for w in support}
            if ready(support) and not selected.issuperset(ids):
                selected.update(ids)
                yield support


@torch.no_grad()
def rebind(bank, previous, changed):
    """Rebuild only the values touched by this observation or its correction."""
    affected = {c.address: c for c in changed.cells if c.field in WORDS}
    consumed = {j for c in changed.cells for j in (*c.witnesses, *c.old) if j != changed.turn}
    superseded = set()
    for row in previous.rows if consumed else ():
        if row.turn in consumed:
            superseded.add(row.turn)
            for c in row.cells:
                if c.field in WORDS:
                    affected.setdefault(c.address, c)
    if not affected:
        return previous.habits
    groups = {k: {} for k in affected}
    keep = []
    for pattern in previous.habits:
        key = address(pattern)
        if key not in affected:
            keep.append(pattern)
        else:
            groups[key].update((w.turn, w) for w in pattern.support if w.turn not in superseded)
    for key, bucket in groups.items():
        for position in previous.postings.get(key, ()):
            row = previous.rows[position]
            if row.turn not in superseded:
                c = row.get(key[0])
                if c is not None and c.address == key:
                    bucket[row.turn] = episode(row, c)
        current = changed.get(key[0])
        if current is not None and current.address == key:
            bucket[changed.turn] = episode(changed, current)
    for key, cell in affected.items():
        for support in sequences(groups[key].values()):
            new = distill(bank.imprint, cell.field, cell.factors, support)
            if new is not None:
                keep.append(new)
    if len(keep) > 96:
        strength = salience(bank.duration, keep, previous.day, previous.turn)
        # Retain the best grounded patterns under the original profile limit.
        active = set(
            sorted(
                range(len(keep)),
                key=lambda i: (strength[i], max(x.turn for x in keep[i].support)),
                reverse=True,
            )[:96]
        )
        keep = [p for i, p in enumerate(keep) if i in active]
    return tuple(keep)


@torch.no_grad()
def recall(bank, state, focus):
    """Deduplicate agreement by value and day. Age only the relevant evidence."""
    requested = {c.address for c in focus.anchors}
    series, directions = defaultdict(dict), {}
    for pattern in state.habits:
        if pattern.field != focus.target or float(pattern.direction[0].norm()) < 0.80:
            continue
        key = address(pattern)
        directions[key] = pattern.direction
        for obs in pattern.support:
            if requested.issubset(dict(obs.conditions)):
                series[key][obs.turn] = obs
    candidates = []
    for key, witnesses in series.items():
        support = independent(witnesses.values())
        if ready(support):
            candidates.append(Pattern(focus.target, directions[key], support))
    scores = salience(bank.duration, candidates, state.day, state.turn)
    possible = sorted(
        (
            (len(p.support), confidence, p)
            for p, confidence in zip(candidates, scores, strict=True)
            if confidence >= 0.33
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    if not possible:
        return Outcome("missing", focus.target)
    if len(possible) > 1 and possible[0][0] == possible[1][0]:
        return Outcome("ambiguous", focus.target)
    _, trust, winner = possible[0]
    attribution = defaultdict(set)
    for w in winner.support:
        attribution[focus.target].update(w.sources)
        for cue, sources in w.conditions:
            if cue in requested:
                attribution[cue[0]].update(sources)
    value = bank.decode(Cell(focus.target, winner.direction, ()))
    trace = tuple((field, tuple(sorted(refs))) for field, refs in sorted(attribution.items()))
    all_refs = tuple(sorted({n for _, refs in trace for n in refs}))
    return Outcome("answer", focus.target, value, all_refs, trust=trust, trace=trace)
