"""Per-profile online class regression. Each object supplies one independent training example.

Only the outcome direction, concept codes, time and evidence IDs survive consolidation.
A correction retracts the old member before replay. Model predictions are never observations.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .plasticity import Fast

# A class row is sparse. Different profiles never share learned deltas.
MAX_ROWS = 48
MAX_SUPPORT = 48
Word = tuple[int, ...]


class Example(NamedTuple):
    member: Word
    outcome: Word
    day: int
    class_source: int
    outcome_source: int


@dataclass(frozen=True)
class Trend:
    group: Word
    task: int
    labels: tuple[Word, ...]
    support: tuple[Example, ...]
    learned: Fast

    @classmethod
    def fit(cls, model, group, task, examples, old=None):
        items = tuple(examples[-MAX_SUPPORT:])
        labels = tuple(dict.fromkeys(e.outcome for e in items))
        state = model.start(torch.zeros(1, len(labels)))
        last = items[0].day
        start = 0
        if old and items[:-1] == old.support:
            # A new output dimension expands this one fast parameter row.
            v = old.learned
            state = Fast(
                torch.nn.functional.pad(v.weight, (0, len(labels) - len(old.labels))),
                v.exposure,
                v.hidden,
            )
            start = len(items) - 1
            last = old.support[-1].day
        for e in items[start:]:
            if e.day < last:
                raise ValueError("retrograde training example")
            y = torch.zeros_like(state.weight)
            y[0, labels.index(e.outcome)] = 1.0
            state = model.observe(
                state, y, torch.tensor([e.day - last], dtype=torch.float32), torch.ones(1)
            )
            last = e.day
        return cls(group, task, labels, items, state)

    def estimate(self, model, day, without=""):
        state = self.learned
        if without == "weight":
            state = state._replace(weight=torch.zeros_like(state.weight))
        gap = day - self.support[-1].day
        if gap < 0:
            raise ValueError("query before last observation")
        score, certainty = model.predict(state, torch.tensor([gap], dtype=torch.float32))
        probable = self.labels[int(score.argmax())]
        conf = float(certainty.sigmoid())
        data = dict(
            examples=len(self.support),
            dates=1 + int(state.exposure[0, 1]),
            confidence=round(conf, 6),
            weight_norm=round(float(state.weight.norm()), 6),
            turns=[[x.class_source, x.outcome_source] for x in self.support],
        )
        # No answer without a nonzero trained direction, even if the confidence head extrapolates.
        return (probable if conf >= 0.80 and float(score.max()) > 0 else ()), data


def member_class(rows, member):
    # Use only an observation, never a prior prediction or a similarity match.
    return max(
        ((row.group, x.class_source) for row in rows for x in row.support if x.member == member),
        key=lambda a: a[1],
        default=None,
    )


def learn(model, rows, task, group, sample):
    """Reassigning a member or correcting a trait also removes its influence from the old group."""
    previous = None
    revised = []
    for row in rows:
        if row.task != task:
            revised.append(row)
            continue
        prior_item = next((x for x in row.support if x.member == sample.member), None)
        if prior_item and (
            prior_item.outcome_source > sample.outcome_source
            or prior_item.class_source > sample.class_source
        ):
            return rows
        kept = tuple(x for x in row.support if x.member != sample.member)
        if row.group == group:
            previous = row
            if any(x.member == sample.member and x.outcome == sample.outcome for x in row.support):
                return rows
        elif kept:
            revised.append(row if kept == row.support else Trend.fit(model, row.group, task, kept))
    prior = tuple(x for x in previous.support if x.member != sample.member) if previous else ()
    revised.append(Trend.fit(model, group, task, (*prior, sample), previous))
    return tuple(revised[-MAX_ROWS:])


def reclassify(model, rows, member, group, source, day):
    for row in rows:
        if row.group != group:
            item = next((x for x in row.support if x.member == member), None)
            if item is not None:
                rows = learn(model, rows, row.task, group, item._replace(class_source=source, day=day))
    return rows
