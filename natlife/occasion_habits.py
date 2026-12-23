"""Accumulate repeating outcomes without treating a habit as a dated episode.

A separate slow factor is written only after independent event dates.
An evidence entry has a date, source numbers and numeric condition
fingerprints. It cannot reconstruct a missing value after the slow factor
is removed. Retraction replays surviving support, never a model answer.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .durability import features
from .occasion_model import WORDS


@dataclass(frozen=True)
class Witness:
    day: int
    turn: int
    certainty: float
    impact: float
    sources: tuple
    conditions: tuple


@dataclass(frozen=True)
class Pattern:
    field: str
    direction: torch.Tensor
    support: tuple

    def size(self):
        return self.direction.numel()


def episode(row, cell):
    others = tuple((c.address, c.witnesses) for c in row.cells if c.field not in ("day", cell.field))
    return Witness(row.happened, row.turn, row.reliability, row.impact, cell.witnesses, others)


def independent(group):
    # One update per occurrence date, even if it is retold on later dates.
    days = {}
    for obs in sorted(group, key=lambda x: x.turn):
        days[obs.day] = obs
    return tuple(days[k] for k in sorted(days)[-12:])


def ready(samples):
    return len(samples) >= 3 and samples[-1].day - samples[0].day >= 4


@torch.no_grad()
def distill(net, field, factors, series, reset=False):
    support = independent(series)
    if not ready(support):
        return None
    prior = None
    vector = torch.nn.functional.normalize(factors[0], dim=0)
    for k, obs in enumerate(support):
        gap = obs.day - support[k - 1].day if k else 0
        load = max(0, obs.turn - support[k - 1].turn - 1) if k else 0
        prior = net.update(
            vector, None if reset else prior, k, gap, obs.impact, obs.certainty, False, load
        )
    power = prior.norm()
    if power < 0.80:
        return None
    matrix = torch.nn.functional.normalize(factors, dim=-1) * power
    return Pattern(field, nn.Parameter(matrix, requires_grad=False), support)


def salience(duration, patterns, day, turn):
    if not patterns:
        return []
    stats = []
    for p in patterns:
        a = p.support
        span = a[-1].day - a[0].day
        stats.append(
            (
                len(a),
                span,
                sum(s.impact for s in a) / len(a),
                0,
                span / (len(a) - 1),
                max(y.day - x.day for x, y in zip(a, a[1:])),
                day - a[-1].day,
                turn - max(x.turn for x in a),
            )
        )
    days, span, impact, corrected, mean, gap, age, interference = torch.tensor(
        stats, dtype=torch.float32
    ).unbind(-1)
    history = features(days, span, impact, corrected, mean, gap)
    return duration(history, age, interference).sigmoid().tolist()


def retain(duration, patterns, day, turn):
    return tuple(
        p for p, s in zip(patterns, salience(duration, patterns, day, turn), strict=True) if s >= 0.08
    )


def learn(model, state, event, prior=None, *, reset=False):
    """Combine only observations supporting the *same outcome*. A correction
    removes the superseded event from its old group before admitting the new one.
    """
    rows = state.rows
    known = list(state.habits)
    changed = {c.address: c for c in event.cells if c.field in WORDS}
    if prior is not None:
        changed.update(
            {c.address: c for c in prior.cells if c.field in WORDS and c.address not in changed}
        )
    for address, cell in changed.items():
        series = {}
        for index, pattern in enumerate(known):
            if pattern.field != cell.field:
                continue
            if (
                float(torch.nn.functional.cosine_similarity(pattern.direction[0], cell.key, dim=0))
                > 0.975
            ):
                series.update({w.turn: w for w in pattern.support})
                known.pop(index)
                break
        # Up to promotion, this uses only the bounded episodic weights.
        for row in rows:
            other = row.get(cell.field)
            if other is not None and other.address == address:
                series[row.turn] = episode(row, other)
        if prior is not None:
            series.pop(prior.turn, None)
        fresh = event.get(cell.field)
        if fresh is not None and fresh.address == address:
            series[event.turn] = episode(event, fresh)
        updated = distill(model.imprint, cell.field, cell.factors, tuple(series.values()), reset=reset)
        if updated:
            known.append(updated)
    return tuple(known[-96:])


def recall(model, state, focus):
    from .occasion_bank import Cell, Outcome

    target = focus.target
    cues = {x.address for x in focus.anchors}
    relevant = tuple(p for p in state.habits if p.field == target)
    scores = salience(model.duration, relevant, state.day, state.turn)
    candidates = []
    for p, score in zip(relevant, scores, strict=True):
        if score < 0.33 or float(p.direction[0].norm()) < 0.80:
            continue
        group = tuple(w for w in p.support if cues.issubset(dict(w.conditions)))
        if not ready(group):
            continue
        refs = set()
        for w in group:
            refs.update(w.sources)
            for key, proof in w.conditions:
                if key in cues:
                    refs.update(proof)
        candidates.append((len(group), score, p, tuple(sorted(refs))))
    if not candidates:
        return Outcome("missing", target)
    candidates.sort(key=lambda z: z[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        return Outcome("ambiguous", target)
    _, p, pattern, refs = candidates[0]
    fact = Cell(target, pattern.direction, refs)
    return Outcome("answer", target, model.decode(fact), refs, trace=((target, refs),), trust=p)
