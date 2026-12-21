"""Serialization boundary for local learned state. No question, response or queued message fields."""

import torch

from .binding import restore_rows
from .cue_archive import FILTER_SIZE, MAX_ARCHIVE, Trace
from .experience_rows import MAX_ROWS, MAX_SUPPORT, Example, Trend
from .growth_memory import Episodes, Experience
from .plasticity import Consolidator, Fast
from .incremental import WARM_CAP


def dump_experience(state):
    return dict(
        episodes=state.episodic._asdict() if state.episodic else None,
        archive=[tuple(t) for t in state.archive],
        recent=state.recent if state.episodic else (),
        dropped=hex(state.dropped),
        parents=state.parents,
        **(
            dict(bindings=[r.to_dict() for r in state.bindings], clock=state.clock)
            if state.clock or state.bindings
            else {}
        ),
        **(dict(drafts=[r.to_dict() for r in state.drafts]) if state.drafts else {}),
        trends=[
            dict(
                group=r.group,
                task=r.task,
                labels=r.labels,
                examples=[tuple(x) for x in r.support],
                fast=r.learned._asdict(),
            )
            for r in state.trends
        ],
    )


def finite(x):
    if not torch.is_tensor(x) or not x.isfinite().all():
        raise ValueError("nonfinite experience")
    return x


def load_experience(data):
    if len(data["trends"]) > MAX_ROWS:
        raise ValueError("too many learned rows")
    records = data["episodes"]
    episodic = None
    if records is not None:
        episodic = Episodes(**{k: finite(v) for k, v in records.items()})
        n = len(episodic.key)
        expected = ((n, 512), (n, 512), (n, 6), (n,), (n,), (n,))
        if not 0 < n <= 128 or tuple(tuple(t.shape) for t in episodic) != expected:
            raise ValueError("incompatible experience dimensions")
    rows = []
    for row in data["trends"]:
        labels = tuple(row["labels"])
        support = tuple(Example(*x) for x in row["examples"])
        learned = Fast(**{k: finite(v) for k, v in row["fast"].items()})
        if (
            not 0 < len(labels) <= len(support) <= MAX_SUPPORT
            or learned.weight.shape != (1, len(labels))
            or learned.hidden.shape != (1, Consolidator.width)
            or learned.exposure.shape != (1, 2)
            or labels != tuple(dict.fromkeys(x.outcome for x in support))
            or len(set(x.member for x in support)) != len(support)
            or row["task"] not in (4, 5)
        ):
            raise ValueError("incompatible learned state")
        rows.append(Trend(row["group"], row["task"], labels, support, learned))
    archive = tuple(Trace(*row) for row in data.get("archive", ()))
    recent = tuple(data.get("recent", ()))
    dropped = int(data.get("dropped", "0x0"), 16)
    if (
        len(archive) > MAX_ARCHIVE
        or dropped.bit_length() > FILTER_SIZE
        or (recent and (not episodic or len(recent) != len(episodic.key)))
    ):
        raise ValueError("inconsistent cue history")
    previous = 0
    for t in archive:
        if not 0 <= t.relation < 6 or not 0 <= t.impact <= 1 or t.source <= previous or t.day < 0:
            raise ValueError("invalid archived observation")
        previous = t.source
    if episodic and (
        int(episodic.source[0]) <= previous
        or not (episodic.source[1:] > episodic.source[:-1]).all()
        or not (episodic.when[1:] >= episodic.when[:-1]).all()
    ):
        raise ValueError("invalid provenance")
    for key, value in (*recent, *((t.key, t.value) for t in archive)):
        if any(
            not 0 < len(w) <= 8 or any(type(i) != int or not 8 <= i < 22024 for i in w)
            for w in (key, value)
        ):
            raise ValueError("invalid concept")
    parents = tuple(data.get("parents", ()))
    if (
        len(parents) > 2176
        or any(not 0 < parent < child for child, parent in parents)
        or len(dict(parents)) != len(parents)
    ):
        raise ValueError("invalid observation ancestry")
    clock = data.get("clock", 0)
    bindings = restore_rows(data.get("bindings", ()), clock)
    drafts = restore_rows(data.get("drafts", ()), clock, minimum=1, capacity=WARM_CAP)
    if len({(r.key, r.relation) for r in (*bindings, *drafts)}) != len(bindings)+len(drafts):
        raise ValueError("duplicate warm/durable concept")
    if len({r.stamp for r in (*bindings, *drafts)}) != len(bindings)+len(drafts):
        raise ValueError("duplicated concept clock")
    return Experience(episodic, tuple(rows), archive, recent, dropped, parents, bindings, clock, drafts)
