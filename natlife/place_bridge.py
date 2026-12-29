"""Share supported *concepts*, never utterance text, between location and speech views.

Reads are transient. Evidence is re-queried after every scene change. A verified
observation can be written once on the accepted branch. No incremental weight
update is triggered by reading, imagining, repeating a report or asking why.
"""

from dataclasses import dataclass, replace

from .claims_dynamics import Evidence
from .growth_language import EDGES, WIDTH, Reading
from .growth_memory import codes
from .timeline import decode


@dataclass(frozen=True)
class Located:
    record: Evidence
    confidence: float
    route: tuple


@dataclass(frozen=True)
class ConceptLink:
    graph: object
    memory: object
    ablate: str = ""

    def recall(self, key, turn, day):
        if self.ablate in ("focus", "memory", "graph") or not self.memory:
            return None
        start = codes(key[1])
        if not 0 < len(start) <= WIDTH or decode(start) != key[1]:
            return None
        path = self.graph.query(self.memory, start, "where", day, self.ablate)
        if (
            not path.settled
            or not path.words
            or not path.sources
            or path.confidence < 0.78
            or path.evidence.bounded
            or path.evidence.alternatives
            or len(path.words) != len(path.relations)
            or path.relations[-1] != EDGES.index("located")
            or any(i not in (EDGES.index("container"), EDGES.index("located"))
                   for i in path.relations)
        ):
            return None
        ids = tuple(dict.fromkeys((*path.sources, *path.evidence.support)))
        if not all(0 < i < turn for i in ids):
            return None
        latest = max(ids)
        facts = Evidence(
            key, path.value, "statement", latest, day, antecedents=tuple(i for i in ids if i != latest)
        )
        return Located(facts, path.confidence, path.sources)

    def commit(self, acquired, trace, reading, turn, day):
        accepted = self.store(acquired, trace, reading, turn, day)
        if reading.action != "truth" or not reading.known or not reading.route or reading.conflict:
            return accepted
        # Carry a question address, not a graph walk. A request for evidence
        # must reopen the graph and recover its own supporting turns.
        from .growth_session import Attention, Cue, Turn

        question = Cue(codes(trace.focus[1]), "where", turn, day)
        return replace(
            accepted,
            attention=Attention(
                recent=question, question=question, previous=Turn("evidence", turn, day)
            ),
        )

    def store(self, acquired, trace, reading, turn, day):
        # The speculative branch cannot change profile memory.
        if (
            not reading.committed
            or reading.conflict
            or not reading.known
            or reading.confidence < 0.80
            or turn not in reading.sources
            or self.ablate in ("write", "focus", "memory", "graph")
        ):
            return acquired
        rows = [
            x
            for x in trace.rows
            if x.turn == turn
            and x.key == trace.focus
            and not x.chain
            and x.mode in ("verified", "corrected")
        ]
        if len(rows) != 1:
            return acquired
        seen = rows[0]
        if not all(
            0 < len(codes(w)) <= WIDTH and decode(codes(w)) == w for w in (seen.key[1], seen.value)
        ):
            return acquired
        event = Reading("located", seen.key[1], seen.value, reading.confidence, reading.confidence)
        updated = self.graph.record(acquired.memory, event, day, turn, self.ablate)
        return replace(acquired, memory=updated)
