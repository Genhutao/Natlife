"""Portable, bounded, profile-local episode weights.

Short focus, exploratory reads and pending speech are deliberately excluded.
Keys remain float32 to keep their sign fingerprints stable. Lexical factors
are compacted separately. These parameters can recover personal information
and must be treated as private, just like the other personal projections.
"""

import torch
from torch import nn

from .native_projection import HORIZON, WIDTH
from .occasion_bank import Cell, Diary, Event
from .occasion_habits import Pattern, Witness, ready
from .occasion_model import FIELDS, WORDS

VERSION = 1


def check(condition):
    if not condition:
        raise ValueError("invalid episodic profile")


def dump(model, diary):
    factors = []

    def add(weights):
        factors.append(weights.detach())
        return len(factors) - 1

    rows = []
    for e in diary.rows:
        cells = tuple((FIELDS.index(c.field), add(c.factors), c.witnesses, c.old) for c in e.cells)
        rows.append((e.happened, e.told, e.turn, cells, e.impact, e.reliability))
    patterns = []
    for p in diary.habits:
        obs = []
        for w in p.support:
            conditions = tuple((FIELDS.index(k), key.hex(), refs) for (k, key), refs in w.conditions)
            obs.append((w.day, w.turn, w.certainty, w.impact, w.sources, conditions))
        patterns.append((FIELDS.index(p.field), add(p.direction), tuple(obs)))
    packed = torch.stack(factors) if factors else torch.empty(0, HORIZON + 1, WIDTH)
    return dict(
        version=VERSION,
        basis=model.identity,
        turn=diary.turn,
        day=diary.day,
        rows=tuple(rows),
        patterns=tuple(patterns),
        keys=packed[:, 0].clone(),
        values=packed[:, 1:].half(),
    )


def number(x, low, high):
    check(type(x) is int and low <= x <= high)
    return x


def unit(x):
    check(type(x) in (float, int) and 0 <= x <= 1)
    return float(x)


def witnesses(ids, turn, *, allow_empty=False):
    check(type(ids) is tuple and (0 if allow_empty else 1) <= len(ids) <= 8)
    previous = 0
    for i in ids:
        previous = number(i, previous + 1, turn)
    return ids


def field(index):
    return FIELDS[number(index, 0, len(FIELDS) - 1)]


def load(model, packed, saved, turn):
    check(packed["version"] == VERSION and packed["basis"] == model.identity)
    seen = number(packed["turn"], 0, turn)
    day = number(packed["day"], 0, saved)
    rows = packed["rows"]
    stable = packed["patterns"]
    check(len(rows) <= model.capacity and len(stable) <= 96)
    count = sum(len(r[3]) for r in rows) + len(stable)
    check(count <= model.capacity * len(FIELDS) + 96)
    keys, values = packed["keys"], packed["values"]
    for t, shape, dtype in (
        (keys, (count, WIDTH), torch.float32),
        (values, (count, HORIZON, WIDTH), torch.float16),
    ):
        check(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and t.shape == shape
            and t.dtype == dtype
        )
        check(bool(torch.isfinite(t).all()))
    powers = keys.norm(dim=-1)
    check(bool(((powers >= 0.79999) & (powers < 1.001)).all()))
    check(bool((values.float().norm(dim=-1) - powers[:, None]).abs().lt(0.001).all()))
    used = set()

    def param(j, slow=False):
        number(j, 0, count - 1)
        check(j not in used)
        used.add(j)
        if not slow:
            check(abs(float(powers[j]) - 1) < 1e-5)
        return nn.Parameter(torch.cat((keys[j, None], values[j].float())), requires_grad=False)

    history = []
    last = 0
    told = 0
    for when, now, i, cells, impact, reliability in rows:
        last = number(i, last + 1, seen)
        told = number(now, told, day)
        number(when, 0, told)
        check(2 <= len(cells) <= len(FIELDS))
        payload = {}
        for k, j, refs, stale in cells:
            name = field(k)
            check(name not in payload)
            proof = witnesses(refs, i)
            old = witnesses(stale, proof[0] - 1, allow_empty=True)
            payload[name] = model.annotate(Cell(name, param(j), proof, old))
        check("day" in payload and model.decode(payload["day"]) == str(when))
        history.append(Event(when, now, i, tuple(payload.values()), unit(impact), unit(reliability)))
    habits = []
    for k, j, series in stable:
        name = field(k)
        check(name in WORDS and 3 <= len(series) <= 12)
        support = []
        previous = -1
        for when, i, confidence, impact, refs, conditions in series:
            previous = number(when, previous + 1, day)
            number(i, 1, seen)
            check(len(conditions) <= len(FIELDS) - 2)
            cues = {}
            for index, code, ids in conditions:
                attr = field(index)
                check(attr not in cues and attr not in ("day", name))
                check(type(code) is str and len(code) == 24)
                key = bytes.fromhex(code)
                check(len(key) == 12)
                cues[attr] = ((attr, key), witnesses(ids, i))
            support.append(
                Witness(
                    when, i, unit(confidence), unit(impact), witnesses(refs, i), tuple(cues.values())
                )
            )
        check(ready(support) and len({w.turn for w in support}) == len(support))
        habits.append(Pattern(name, param(j, True), tuple(support)))
    check(len(used) == count)
    return Diary(tuple(history), None, 0, seen, day, tuple(habits))
