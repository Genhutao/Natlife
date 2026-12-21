"""Temporary concept directions learned before long-term consolidation.

A short-lived row is not an answer source. The next observation can train
that direction even after the full ephemerals have been discarded. Promotion
requires both multiple independent dates and calibrated agreement.
"""

from dataclasses import replace

from .binding import CAP, DEPTH, SEMANTIC, Binding, Witness, chances, compress
from .growth_language import WIDTH

WARM_CAP = 128
EXPIRY = 31
MIN_DATES = 3


def viable(row, day, clock):
    return row.age(day) <= EXPIRY and clock - row.stamp <= 2176


def advance(g, before, after, new, reliability, without=""):
    clock = before.clock + 1
    warm = before.drafts
    cold = before.bindings
    for rows in (cold, warm):
        if rows and (rows[-1].witnesses[-1].turn >= new.source or rows[-1].age(new.day) < 0):
            raise ValueError("out-of-order concept update")
    if clock % 64 == 0 and cold:
        cold = tuple(r for r, p in zip(cold, chances(g, cold, new.day, clock), strict=True) if p >= 0.05)
    warm = tuple(r for r in warm if viable(r, new.day, clock))
    after = replace(after, clock=clock, bindings=cold, drafts=warm)
    if new.relation not in SEMANTIC:
        return after

    def match(row):
        return row.key == new.key and row.relation == new.relation

    durable = next((r for r in cold if match(r)), None)
    draft = next((r for r in warm if match(r)), None)
    prior = durable if durable is not None else draft
    if durable and chances(g, (durable,), new.day, clock)[0] < 0.5:
        prior = None
    if without == "draft" and draft is not None:
        prior = None
    # A correction restarts the confirmation series, including on the same day.
    corrected = False
    if prior is not None:
        consistent = prior.decode(g) == new.value
        corrected = prior.corrected or not consistent
        if not consistent:
            prior = None
        elif not prior.age(new.day):
            return compress(after, new.key, new.relation) if durable else after

    warm = tuple(r for r in warm if not match(r))
    cold = tuple(r for r in cold if not match(r))
    previous = prior.witnesses if prior else ()
    observations = (*previous, Witness(new.day, new.source, new.impact))[-DEPTH:]
    matrix = g.imprint.update(
        g.vector(new.value).view(WIDTH, -1),
        prior.matrix if prior else None,
        len(previous),
        prior.age(new.day) if prior else 0,
        new.impact,
        reliability,
        corrected,
        clock - prior.stamp - 1 if prior else 0,
    )
    candidate = Binding(new.key, new.relation, matrix, observations, corrected, clock)
    if (
        len(observations) >= MIN_DATES
        and float(matrix.norm()) >= 0.80
        and candidate.decode(g) == new.value
        and chances(g, (candidate,), new.day, clock)[0] >= 0.80
    ):
        after = replace(after, bindings=(*cold, candidate)[-CAP:], drafts=warm)
        return compress(after, new.key, new.relation)
    return replace(after, bindings=cold, drafts=(*warm, candidate)[-WARM_CAP:])
