"""Fit-only abstract typing witnesses aligned to AST actions.

No value or runtime type is supplied at inference. Static uncertainty is masked
out of both the next-value and the previous-binding loss.
"""

from __future__ import annotations

import ast
from collections import Counter
from random import Random

import torch

from .program_actions import Invalid
from .program_actions_run import hashed
from .program_binder import Frames, pad, trace, vector
from .program_contract_state import ARGUMENTS, KINDS
from .typed_actions import Trace, signature_syntax
from .typed_actions_course import distort


def kind(shape):
    if shape[0] == "list":
        name = "nested" if shape[1][0] in ("list", "tuple") else "sequence"
    else:
        name = {"num": "number", "fn": "callable", "deque": "sequence"}.get(
            shape[0], shape[0]
        )
    return KINDS.index(name) if name in KINDS else -1


def position(node):
    return node.lineno, node.col_offset, type(node)


class Observed(Trace):
    def __init__(self, code, sig):
        self.known = {}
        super().__init__(code, *sig)

    def record(self, node, value):
        key = position(node)
        typ = kind(value)
        self.known[key] = typ if self.known.get(key, typ) == typ else -1

    def bind(self, target, value):
        self.record(target, value)
        super().bind(target, value)

    def expr(self, node):
        value = super().expr(node)
        if node is not None and hasattr(node, "lineno"):
            self.record(node, value)
        return value


class Aligned(Frames):
    def __init__(self, known):
        super().__init__()
        self.known = known
        self.kinds = {}
        self.alternate = {}

    def step(self, slot, tag, truth, allowed=lambda action: True):
        if truth[0] == "load":
            for name in reversed(self.live):
                alt = ("load", name)
                if alt != truth and allowed(alt):
                    self.alternate[len(self.events)] = alt
                    break
        return super().step(slot, tag, truth, allowed)

    def expr(self, node, tag, want=None):
        self.kinds[len(self.events)] = self.known.get(position(node), -1)
        return super().expr(node, tag, want)

    def target(self, node, role, value="unknown", mode="set"):
        if isinstance(node, ast.Name):
            self.kinds[len(self.events) + 1] = self.known.get(position(node), -1)
        return super().target(node, role, value, mode)


def annotations(canonical, signature, events):
    inputs, result = signature
    if len(inputs) > ARGUMENTS:
        raise ValueError("too many parameters")
    contract = [
        len(inputs),
        *map(kind, inputs),
        *([-1] * (ARGUMENTS - len(inputs))),
        kind(result),
    ]
    known = Observed(canonical, signature).known
    replay = Aligned(known)
    replay.start(ast.parse(canonical).body[0])
    if replay.events != events:
        raise ValueError("annotation actions diverged")
    return (
        contract,
        [replay.kinds.get(i, -1) for i in range(len(events))],
        replay.alternate,
    )


def exposure(train):
    """Include alternate training questions in every overlap screen.

    Include the first surface of every source, conservatively including any
    source subsequently rejected or deduplicated by the course grammar.
    """
    seen = set()
    for q, s, family in train:
        if s not in seen:
            seen.add(s)
            other = distort(q)
            if other != q:
                yield other, s, family


def course(train, data, signatures):
    """Use the same accepted programs, row indices and split as the frozen parent."""
    seen = {}
    labels = []
    kinds = []
    rewrites = []
    swaps = []
    stats = Counter()
    spec = data["spec"]
    actions = {a: i for i, a in enumerate(spec["symbols"]) if i >= 2}
    for q, source, _ in train:
        if source in seen:
            continue
        try:
            canonical, events, _ = trace(source)
        except Invalid:
            seen[source] = None
            stats["invalid"] += 1
            continue
        if canonical in seen:
            seen[source] = seen[canonical]
            stats["aliases"] += 1
            continue
        i = len(labels)
        seen[source] = seen[canonical] = i
        _, _, targets, _, index = data["rows"][i]
        if index != i or [spec["symbols"][j] for j in targets.tolist()] != [
            a for _, _, a in events
        ]:
            raise ValueError("unaligned contract cache")
        if source in signatures:
            sig, method = signatures[source]
        else:
            sig, method = signature_syntax(canonical), "syntax"
        stats[method] += 1
        formal, typed, alternate_actions = annotations(canonical, sig, events)
        swaps.append(
            [
                (j + 1, actions[a])
                for j, a in alternate_actions.items()
                if a in actions and j + 1 < len(events)
            ]
        )
        labels.append(formal)
        kinds.append(typed)
        alternate = distort(q)
        rewrites.append(vector(alternate, spec["vocab"]) if alternate != q else None)
    if len(labels) != len(data["rows"]):
        raise ValueError("program count drift")
    stats["actions"] = sum(map(len, kinds))
    stats["typed_actions"] = sum(sum(t >= 0 for t in row) for row in kinds)
    stats["typed_contracts"] = sum(sum(t >= 0 for t in row[1:]) for row in labels)
    stats["rewrites"] = sum(v is not None for v in rewrites)
    report = {
        "counts": dict(stats),
        "labels": hashed(labels),
        "values": hashed(kinds),
        "alternatives": hashed(swaps),
        "exposure": hashed(list(exposure(train))),
        "rewrites": hashed(
            [r[:, 0].tolist() if r is not None else [] for r in rewrites]
        ),
    }
    return (
        torch.tensor(labels),
        [torch.tensor(v) for v in kinds],
        rewrites,
        swaps,
    ), report


def perturb(x, options, rate, rng):
    # Substitute only alternative loads legal at the clean reference decision.
    # The resulting sequence is training noise, not an executed rollout.
    if not rate:
        return 0
    changed = 0
    for b, row in enumerate(options):
        for t, other in row:
            if rng.random() < rate:
                x[b, t, 0] = other
                changed += 1
    return changed


def batches(data, supervision, batch, rng: Random, epoch, total):
    labels, kinds, rewrites, swaps = supervision
    order = sorted(data["rows"], key=lambda r: len(r[2]) + rng.randrange(23))
    chunks = [order[i : i + batch] for i in range(0, len(order), batch)]
    rng.shuffle(chunks)
    for entries in chunks:
        forms, states, targets, marks, ids = zip(*entries, strict=True)
        qs = [
            rewrites[i]
            if rewrites[i] is not None and rng.random() < 0.25
            else rng.choice(options)
            for i, options in zip(ids, forms, strict=True)
        ]
        x = pad(states)
        changed = perturb(
            x, [swaps[i] for i in ids], 0.08 if epoch <= total * 0.75 else 0.0, rng
        )
        typed = torch.nn.utils.rnn.pad_sequence(
            [kinds[i] for i in ids], batch_first=True, padding_value=-1
        )
        yield (pad(qs), x, pad(targets), pad(marks), labels[list(ids)], typed), changed
