"""Branchable, tensor-only associative observations plus mutable experience in profile weights."""

from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .cue_archive import Trace, fetch, footprint, update
from .experience_rows import Example, Trend, learn, member_class, reclassify
from .growth_graph import Cursor, Signals, unpack
from .growth_language import EDGES, QUESTIONS, WIDTH, GrowthEncoder
from .plasticity import Consolidator
from .spreading import Evidence, Spread
from .timeline import decode, symbols


def codes(word):
    return tuple(symbols(word))


class Episodes(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    kind: torch.Tensor
    when: torch.Tensor
    strength: torch.Tensor
    source: torch.Tensor


@dataclass(frozen=True)
class Experience:
    episodic: Episodes | None = None
    trends: tuple[Trend, ...] = ()
    archive: tuple[Trace, ...] = ()
    recent: tuple[tuple[tuple, tuple], ...] = ()
    dropped: int = 0
    parents: tuple = ()
    bindings: tuple = ()
    clock: int = 0
    drafts: tuple = ()

    @cached_property
    def index(self):
        from .cue_index import CueIndex

        return CueIndex.make(self)


@dataclass(frozen=True)
class Path:
    settled: bool
    sources: tuple[int, ...]
    words: tuple[tuple[int, ...], ...]
    confidence: float
    trend: dict | None = None
    guessed: tuple[int, ...] = ()
    evidence: Evidence = Evidence()
    relations: tuple[int, ...] = ()

    @property
    def value(self):
        return decode(self.words[-1]) if self.settled else decode(self.guessed) if self.guessed else ""


def response_key(left, right):
    # Eighth-order kernel suppresses partial spelling overlaps. Right and left are normalized.
    return (left @ right.T).clamp(0, 1).square().square().square().square()


class Growth:
    def __init__(self, encoder, cursor, learner, capacity=128):
        if capacity <= 0:
            raise ValueError("observation capacity must be positive")
        self.encoder = encoder
        self.cursor = cursor
        self.learner = learner
        self.embedding = F.normalize(encoder.tok_emb.weight.detach(), dim=-1)
        self.capacity = capacity
        self.spread = None
        self.retention = None
        self.imprint = None
        self.reactivation = None
        self.sparse = False

    @classmethod
    def load(cls, cursor="n1_conflicts", encoder="n1_growth", capacity=128, branches=False):
        graph = cls(GrowthEncoder.load(encoder), Cursor.load(cursor), Consolidator.load(), capacity)
        if branches:
            graph.spread = Spread.load()
        return graph

    def vector(self, word):
        if not 0 < len(word) <= WIDTH:
            raise ValueError("invalid mention width")
        v = self.embedding[torch.tensor(word)]
        return F.normalize(F.pad(v, (0, 0, 0, WIDTH - len(word))).flatten(), dim=0)

    def recover(self, vectors):
        raw = vectors.reshape(len(vectors), WIDTH, -1)
        present = raw.norm(dim=-1) > 0.01
        idx = (raw[present] @ self.embedding.T).argmax(-1)
        return tuple(tuple(t.tolist()) for t in idx.split(present.sum(-1).tolist()))

    def addresses(self, mem, start, q, day):
        lag = day - mem.when
        if (lag < 0).any():
            raise ValueError("query before the latest experience")
        return Signals(
            response_key(start[None], mem.key),
            response_key(mem.value, mem.key)[None],
            response_key(mem.key, mem.key)[None],
            mem.kind[None],
            F.one_hot(torch.tensor([QUESTIONS.index(q)]), len(QUESTIONS)).float(),
            lag.float()[None],
            mem.strength[None],
            torch.ones_like(mem.when[None], dtype=torch.bool),
        )

    def extend_where(self, mem, result):
        """Continue a settled where-path over unique, recent container/location rows.

        The learned cursor was trained on short chains. An explicit current memory row
        may safely extend a high-confidence path when the next concept has exactly one
        newest compatible target. Conflicting or weak rows leave the path unchanged.
        """
        container = EDGES.index("container")
        located = EDGES.index("located")
        if (
            mem is None
            or not result.settled
            or not result.words
            or len(result.words) != len(result.relations)
            or result.confidence < 0.78
            or not result.relations
            or result.relations[-1] != located
            or any(kind not in (container, located) for kind in result.relations)
        ):
            return result
        keys = self.recover(mem.key)
        values = self.recover(mem.value)
        kinds = mem.kind.argmax(-1).tolist()
        sources = mem.source.tolist()
        rows = [
            (keys[i], values[i], int(kinds[i]), int(sources[i]))
            for i in range(len(keys))
        ]
        words, relations = list(result.words), list(result.relations)
        used = set(result.sources)
        confidence = float(result.confidence)
        for _ in range(6):
            last = words[-1]
            candidates = [
                row
                for row in rows
                if row[0] == last
                and row[2] in (container, located)
                and row[1] != last
            ]
            if not candidates:
                break
            newest = max(row[3] for row in candidates)
            top = [row for row in candidates if row[3] == newest]
            targets = {row[1] for row in top}
            kinds_top = {row[2] for row in top}
            if len(targets) != 1 or len(kinds_top) != 1:
                break
            target = next(iter(targets))
            if target in words:
                break
            words.append(target)
            relations.append(next(iter(kinds_top)))
            used.add(newest)
        if len(words) == len(result.words):
            return result
        return replace(
            result,
            words=tuple(words),
            relations=tuple(relations),
            sources=tuple(sorted(used)),
            confidence=confidence,
        )

    def restore_traces(self, rows, live):
        extra = Episodes(
            torch.stack([self.vector(x.key) for x in rows]),
            torch.stack([self.vector(x.value) for x in rows]),
            F.one_hot(torch.tensor([x.relation for x in rows]), len(EDGES)).float(),
            torch.tensor([x.day for x in rows]),
            torch.tensor([x.impact for x in rows]),
            torch.tensor([x.source for x in rows]),
        )
        if live is None:
            return extra
        return Episodes(*(torch.cat((a, b)) for a, b in zip(extra, live, strict=True)))

    @torch.inference_mode()
    def query(self, state, start, q, day, without="", *, effort=None):
        mem = state.episodic
        restored, certificate = (), {}
        if state.bindings and self.retention is not None:
            from .binding import active

            restored, certificate = active(self, state, start, day, without)
        indexed = (self.sparse or effort is not None) and without != "archive"
        if indexed and mem is not None and len(state.recent) != len(mem.key):
            indexed = False
        if (state.archive and without != "archive") or indexed:
            bridges = tuple((t.key, t.value) for t in restored)
            live = set() if indexed else None
            selected, complete = fetch(
                state.archive, bridges, start, index=state.index, live_positions=live
            )
            if not complete:
                return Path(False, (), (), 0.0)
            if live is not None and mem is not None:
                order = sorted(live)
                mem = Episodes(*(column[order] for column in mem)) if order else None
            if selected:
                mem = self.restore_traces(selected, mem)
        if restored:
            mem = self.restore_traces(restored, mem)
            # Preserve source chronology across archived, live, and parameter reads.
            order = mem.source.argsort()
            mem = Episodes(*(col[order] for col in mem))
        result = Path(False, (), (), 1.0)
        if mem is not None:
            x = self.addresses(mem, self.vector(start), q, day)
            if without in x._fields:
                x = x.without(without)
            if effort is not None and self.reactivation is not None and without != "effort":
                x = effort.project(self.reactivation, x, response_key(mem.value, mem.value)[None])
            done, idx, prob = unpack(self.cursor(x, steps=8))[0]
            src = tuple(int(mem.source[i]) for i in idx)
            words = self.recover(mem.value[list(idx)]) if idx else ()
            if (
                q == "original"
                and without != "archive"
                and state.dropped
                and any(state.dropped & footprint(k) for k in (start, *words[:-1]))
            ):
                return Path(False, (), (), 0.0)
            result = Path(
                done and prob >= 0.70,
                src,
                words,
                prob,
                relations=tuple(int(mem.kind[i].argmax()) for i in idx),
            )
            if q == "where" and without not in ("graph", "memory"):
                result = self.extend_where(mem, result)
            if self.spread is not None and without not in ("branches", "experience"):
                matching = response_key(mem.value, mem.value)[None]
                evidence = self.spread.explain(
                    x, matching, mem.source, idx, result.settled, state.parents
                )
                result = replace(result, evidence=evidence)
            backed = tuple(
                certificate[n]
                for n in dict.fromkeys((*src, *result.evidence.support))
                if n in certificate
            )
            if backed:
                from .spreading import mentions

                # Consolidated rows can each contain several pronoun references.
                # Recover the ancestors of all supporting days, not just the newest.
                evidence = replace(result.evidence, bindings=backed)
                ancestors = mentions(state.parents, (*result.sources, *evidence.support))
                result = replace(result, evidence=replace(evidence, origins=ancestors))
        if (
            result.settled
            or q not in ("purpose", "property")
            or without in ("experience", "no_transfer")
        ):
            return result
        task = QUESTIONS.index(q)
        # A generalization may be requested for a class or an individual. Never write it back as observed.
        for group in (*result.words, start):
            row = next((g for g in state.trends if g.group == group and g.task == task), None)
            if row is not None:
                guess, info = row.estimate(self.learner, day, without)
                return replace(result, guessed=guess, trend=info)
        return result

    @torch.inference_mode()
    def record(self, state, reading, day, turn, without="", *, parent=None):
        if reading.act not in EDGES or without == "write":
            return state
        mem = state.episodic
        if mem is not None and (int(mem.when[-1]) > day or int(mem.source[-1]) >= turn):
            raise ValueError("non-monotone experience")
        x, y = codes(reading.subject), codes(reading.value)
        idx = EDGES.index(reading.act)
        new = Episodes(
            self.vector(x)[None],
            self.vector(y)[None],
            F.one_hot(torch.tensor([idx]), len(EDGES)).float(),
            torch.tensor([day]),
            torch.tensor([reading.strength]),
            torch.tensor([turn]),
        )
        archive, dropped = state.archive, state.dropped
        recent = state.recent if mem else ()
        if mem and len(recent) != len(mem.key):
            recent = tuple(zip(self.recover(mem.key), self.recover(mem.value), strict=True))
        if mem is not None and len(mem.key) >= self.capacity and without != "archive":
            evicted = Trace(
                *recent[0],
                int(mem.kind[0].argmax()),
                int(mem.when[0]),
                float(mem.strength[0]),
                int(mem.source[0]),
            )
            archive, dropped = update(archive, dropped, evicted)
        recent = (*recent, (x, y))[-self.capacity :]
        updated = (
            new
            if mem is None
            else Episodes(
                *(torch.cat((a, b), 0)[-self.capacity :].clone() for a, b in zip(mem, new, strict=True))
            )
        )
        rows = state.trends
        if without != "experience" and reading.act in ("type", "trait", "use"):
            if reading.act == "type":
                group, origin = y, turn
                rows = reclassify(self.learner, rows, x, y, turn, day)
                for task in ("property", "purpose"):
                    earlier = self.query(state, x, task, day, without="no_transfer")
                    if earlier.settled and len(earlier.sources) == 1:
                        rows = learn(
                            self.learner,
                            rows,
                            QUESTIONS.index(task),
                            group,
                            Example(x, earlier.words[0], day, origin, earlier.sources[0]),
                        )
            else:
                category = self.query(state, x, "kind", day, without="no_transfer")
                known = member_class(rows, x)
                if (
                    category.settled
                    and len(category.sources) == 1
                    and (not known or category.sources[0] >= known[1])
                ):
                    known = category.words[0], category.sources[0]
                if known:
                    group, source = known
                    rows = learn(self.learner, rows, idx, group, Example(x, y, day, source, turn))
        parents = state.parents
        if parent is not None:
            if not 0 < parent < turn:
                raise ValueError("a reference must precede its observation")
            parents = (*parents, (turn, parent))[-2176:]
        result = replace(
            state,
            episodic=updated,
            trends=rows,
            archive=archive,
            recent=recent,
            dropped=dropped,
            parents=parents,
        )
        if self.retention is not None and without not in ("experience", "binding"):
            from .binding import commit

            trace = Trace(x, y, idx, day, reading.strength, turn)
            if self.imprint is not None:
                from .incremental import advance

                result = advance(self, state, result, trace, reading.confidence, without)
            else:
                result = commit(self, state, result, trace)
        return result
