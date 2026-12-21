"""Sparse lifelong rows keyed by (concept, relation), with no target strings or answer table.

Before promotion a binding only exists in ordinary concept memory. A row is
created from convergent evidence on separate days and replaces those observations.
Conflicting new evidence immediately retracts that row, including when simulation
branches share a prior state. No generated answer is an observation.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch

from .cue_archive import Trace
from .durability import features
from .growth_language import EDGES, WIDTH
from .timeline import decode

CAP = 96
DEPTH = 16
SEMANTIC = tuple(EDGES.index(n) for n in ("type", "trait", "use"))


class Witness(NamedTuple):
    day: int
    turn: int
    salience: float


@dataclass(frozen=True)
class Binding:
    key: tuple
    relation: int
    matrix: torch.Tensor
    witnesses: tuple
    corrected: bool
    stamp: int

    def age(self, day):
        return day - self.witnesses[-1].day

    def description(self):
        days = [t.day for t in self.witnesses]
        gap = [b - a for a, b in zip(days, days[1:])]
        impact = max(x.salience for x in self.witnesses)
        return (
            len(days),
            days[-1] - days[0],
            impact,
            float(self.corrected),
            sum(gap) / len(gap),
            max(gap),
        )

    def decode(self, g):
        if not self.matrix.any():
            return ()
        # Output projection is the frozen concept embedding shared across all
        # people. Only this user's plastic matrix contains the target direction.
        word = g.recover(self.matrix.flatten()[None])[0]
        if not word or any(x < 8 for x in word):
            return ()
        try:
            decode(word)
        except (ValueError, UnicodeError):
            return ()
        direction = g.vector(word)
        cosine = torch.nn.functional.cosine_similarity(self.matrix.flatten(), direction, dim=0)
        return word if float(cosine) > 0.98 else ()

    def to_dict(self):
        return dict(
            key=self.key,
            relation=self.relation,
            matrix=self.matrix,
            witnesses=[tuple(x) for x in self.witnesses],
            corrected=self.corrected,
            stamp=self.stamp,
        )


def restore_rows(rows, clock, *, minimum=3, capacity=CAP):
    if type(clock) != int or clock < 0 or len(rows) > capacity:
        raise ValueError("bad consolidation count")
    seen = set()
    result = []
    previous = 0
    for row in rows:
        key = tuple(row["key"])
        relation = row["relation"]
        matrix = row["matrix"]
        src = tuple(Witness(*p) for p in row["witnesses"])
        stamp = row["stamp"]
        if (
            type(relation) != int
            or relation not in SEMANTIC
            or not 1 <= len(key) <= WIDTH
            or any(type(c) != int or not 8 <= c < 22024 for c in key)
            or (key, relation) in seen
            or not torch.is_tensor(matrix)
            or matrix.shape != (WIDTH, 64)
            or matrix.dtype != torch.float32
            or not matrix.isfinite().all()
            or not 0 < float(matrix.norm()) <= 1.01
            or type(row["corrected"]) != bool
            or type(stamp) != int
            or not previous < stamp <= clock
            or not minimum <= len(src) <= DEPTH
            or any(
                type(t.day) != int
                or type(t.turn) != int
                or t.day <= 0
                or t.turn <= 0
                or not 0 <= t.salience <= 1
                for t in src
            )
            or any(a.day >= b.day or a.turn >= b.turn for a, b in zip(src, src[1:]))
        ):
            raise ValueError("invalid consolidated binding")
        previous = stamp
        seen.add((key, relation))
        result.append(Binding(key, relation, matrix, src, row["corrected"], stamp))
    return tuple(result)


def chances(g, rows, day, clock, without=""):
    if not rows:
        return ()
    h = torch.tensor([r.description() for r in rows])
    intervals = torch.tensor([r.age(day) for r in rows])
    burden = torch.tensor([clock - r.stamp for r in rows])
    if (intervals < 0).any() or (burden < 0).any():
        raise ValueError("reverse memory time")
    if without == "significance":
        h[:, 2] = 0
    if without == "interference":
        burden.zero_()
    if without == "elapsed":
        intervals.zero_()
    return g.retention(features(*h.unbind(1)), intervals, burden).sigmoid().tolist()


def fit(g, word, witnesses, prior=None):
    # The shared optimizer predicts how much residual to learn on each
    # independent encounter. The resulting position->embedding weights alone
    # suffice to decode the concept. No stored word is used at read time.
    target = g.vector(word).view(WIDTH, -1)
    state = g.learner.start(torch.zeros(1, 1))
    matrix = torch.zeros_like(target) if prior is None else prior.matrix
    previous = witnesses[0].day
    for i, w in enumerate(witnesses):
        gap = torch.tensor([float(w.day - previous)])
        last = state.weight
        state = g.learner.observe(state, torch.ones(1, 1), gap, torch.ones(1))
        if prior is None or i == len(witnesses) - 1:
            retention = torch.exp(-torch.nn.functional.softplus(g.learner.fade) * (gap / 7).clamp(0, 6))
            baseline = last * retention
            eta = ((state.weight - baseline) / (1 - baseline).clamp_min(1e-6)).clamp(0.0, 1.0)
            matrix = retention * matrix
            matrix = matrix + eta * (target - matrix)
        previous = w.day
    return matrix.detach().clone()


def presentations(state, new):
    # Retrieve matching *observations*, stop at an incompatible revision.
    # A hundred repeats on one date yield at most one item.
    days = {new.day: Witness(new.day, new.source, new.impact)}
    live = state.episodic

    def earlier():
        if live is not None:
            for i in range(len(state.recent) - 1, -1, -1):
                subject, value = state.recent[i]
                if subject == new.key and int(live.kind[i].argmax()) == new.relation:
                    yield value, int(live.when[i]), int(live.source[i]), float(live.strength[i])
        for e in reversed(state.archive):
            if e.key == new.key and e.relation == new.relation:
                yield e.value, e.day, e.source, e.impact

    changed = False
    last = new.day
    for word, d, n, s in earlier():
        if d > last or n >= new.source:
            raise ValueError("future presentation")
        if word != new.value:
            changed = True
            break
        if last - d > 31 or len(days) >= DEPTH:
            break
        days[d] = Witness(d, n, s)
        last = d
    return tuple(reversed(tuple(days.values()))), changed


def compress(state, key, relation):
    # Once the value can be reconstructed from the parameter row, retire all
    # redundant statement payloads at this address. Other cues are untouched.
    archive = tuple(x for x in state.archive if x.key != key or x.relation != relation)
    live = state.episodic
    recent = state.recent
    if live is not None:
        keep = [
            i for i, (k, _) in enumerate(recent) if k != key or int(live.kind[i].argmax()) != relation
        ]
        recent = tuple(recent[i] for i in keep)
        live = type(live)(*(v[keep].clone() for v in live)) if keep else None
    return replace(state, episodic=live, archive=archive, recent=recent)


def commit(g, before, after, new):
    clock = before.clock + 1
    weights = before.bindings
    if weights and (
        new.source <= weights[-1].witnesses[-1].turn or new.day < weights[-1].witnesses[-1].day
    ):
        raise ValueError("non-monotone binding")
    # Retire irrecoverable rows during subsequent writes. Re-reading a
    # question never refreshes a row or grants it another day of support.
    if clock % 64 == 0 and weights:
        weights = tuple(
            w for w, p in zip(weights, chances(g, weights, new.day, clock), strict=True) if p >= 0.05
        )
    after = replace(after, clock=clock, bindings=weights)
    if new.relation not in SEMANTIC:
        return after
    address = (new.key, new.relation)
    prior = next((w for w in weights if (w.key, w.relation) == address), None)
    kept = tuple(w for w in weights if (w.key, w.relation) != address)
    if prior is not None:
        if prior.decode(g) != new.value or chances(g, (prior,), new.day, clock)[0] < 0.50:
            return replace(after, bindings=kept)
        if prior.age(new.day) == 0:
            return compress(after, *address)
        support = (*prior.witnesses, Witness(new.day, new.source, new.impact))[-DEPTH:]
        corrected = prior.corrected
    else:
        support, corrected = presentations(before, new)
        if len(support) < 3:
            return after
    candidate = Binding(*address, fit(g, new.value, support, prior), support, corrected, clock)
    if candidate.decode(g) != new.value or chances(g, (candidate,), new.day, clock)[0] < 0.8:
        return replace(after, bindings=kept)
    result = replace(after, bindings=(*kept, candidate)[-CAP:])
    return compress(result, *address)


def active(g, state, start, day, without):
    # Read only the connected component of this cue. Compute lifetime and
    # decode the output direction only for the sparse subgraph that was reached.
    if without in ("experience", "binding", "weight") or not state.bindings:
        return (), {}
    rows = {}
    for w in state.bindings:
        rows.setdefault(w.key, []).append(w)
    links = {}
    for k, v in state.recent:
        links.setdefault(k, set()).add(v)
    if without != "archive":
        for x in state.archive:
            links.setdefault(x.key, set()).add(x.value)
    frontier = {start}
    visited = set()
    extra = []
    certificate = {}
    for _ in range(8):
        next_keys = set()
        candidates = []
        for k in sorted(frontier):
            next_keys.update(links.get(k, ()))
            candidates.extend(rows.get(k, ()))
        for w, p in zip(candidates, chances(g, candidates, day, state.clock, without), strict=True):
            if p < 0.8:
                continue
            word = w.decode(g)
            if not word:
                continue
            next_keys.add(word)
            witness = w.witnesses[-1]
            # The durable projection already paid the learned time penalty.
            # Do not apply the single-episode decay a second time.
            extra.append(Trace(w.key, word, w.relation, day, p, witness.turn))
            certificate[witness.turn] = dict(
                sources=tuple(x.turn for x in w.witnesses),
                days=len(w.witnesses),
                age=w.age(day),
                confidence=round(p, 5),
                norm=round(float(w.matrix.norm()), 5),
                updated=w.corrected,
            )
        visited.update(frontier)
        frontier = next_keys - visited
        if not frontier:
            break
    return tuple(sorted(extra, key=lambda x: x.source)), certificate
