"""Outcome-sensitive action selection. This component is evaluated before committing a turn."""

from dataclasses import dataclass, replace

from .outcome_language import ASPECTS, Reader, parse
from .outcome_memory import MIN_DAYS, Experience, Proposal, decide, observe
from .outcome_update import Optimizer
from .outcome_voice import OutcomeVoice

ASPECT_LABELS = ("效果", "用时", "体力消耗", "心情")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple[int, ...]
    state: Experience
    operation: dict

    def report(self):
        return self.operation


def metrics(m):
    return dict(
        trials=sum(len(r.history) for r in m.rows),
        methods=len(m.rows),
        days=len({d for r in m.rows for d, _, _ in r.history}),
        qualified=sum(not x.contested and len(x.history) >= MIN_DAYS for x in m.rows),
        disputed=sum(x.contested for x in m.rows),
        parameters=m.parameters(),
    )


@dataclass(frozen=True)
class Outcomes:
    reader: Reader
    optimizer: Optimizer
    graph: object
    voice: OutcomeVoice

    @classmethod
    def load(cls, name, graph):
        return cls(Reader.load(name), Optimizer.load(), graph, OutcomeVoice.load("n1_outcome_voice"))

    def step(self, memory, text, turn, day, *, variant=0, without=""):
        event = parse(self.reader, [text])[0]
        if event is None:
            return None
        if event.action in ("observe", "feedback") and (
            event.confidence < 0.96 or event.alignment < 0.80
        ):
            return None
        return self.apply(memory, event, turn, day, variant=variant, without=without)

    def apply(self, memory, event, turn, day, *, variant=0, without=""):
        if not event.valid():
            return None
        state = memory if memory is not None and without != "memory" else Experience()
        before = state.parameters()
        aspect = ASPECTS.index(event.aspect)
        scores = ()
        support = ()
        method = ""
        written = False
        proposal = state.recent(day, turn)
        if event.action in ("feedback", "observe"):
            if without == "focus" and event.action == "feedback":
                return None
            state, row, status = observe(self.optimizer, self.graph, state, event, turn, day)
            if row is None:
                return None
            method = row.emit(self.graph)
            if not method:
                return None
            refs = row.sources()
            support = (len(row.history),)
            written = status not in ("duplicate", "unbound")
            if status in ("duplicate", "conflict"):
                key = status
            elif aspect == 3:
                key = "pleasant" if event.reward == "good" else "unpleasant"
            elif status == "learned":
                key = "noted"
            else:
                key = "improved" if event.reward == "good" else "cost"
        elif event.action == "basis":
            if not proposal or without in ("focus", "weights", "content"):
                return None
            row = state.find((proposal.context, proposal.option, proposal.aspect))
            if row is None:
                return None
            method = row.emit(self.graph)
            if not method:
                return None
            key = status = "basis"
            aspect = row.aspect
            support = (len(row.history),)
            refs = proposal.sources
        else:
            vote = decide(self.optimizer, self.graph, state, event, turn, day, without=without)
            # No personal evidence means no claim on the general question.
            if not vote.votes:
                return None
            status = vote.status
            refs = vote.sources()
            support = tuple(len(s.row.history) for s in vote.votes)
            scores = tuple(round(v.value, 5) for v in vote.votes)
            state = state.clear()
            key = "disputed" if status == "conflict" else status
            if status == "recommend":
                row = vote.votes[0].row
                method = vote.word
                state = replace(state, proposal=Proposal(*row.key, day, turn, refs))
                key = event.aspect
        phrase = self.voice.utter(key, variant, V=method, K=ASPECT_LABELS[aspect], S=str(support[0]))
        op = dict(
            operation="outcome",
            action=event.action,
            aspect=ASPECTS[aspect],
            criterion=ASPECT_LABELS[aspect],
            status=status,
            confidence=round(min(event.confidence, event.alignment), 6),
            sources=list(refs),
            committed=written,
            parameters=state.parameters(),
            change=state.parameters() - before,
            support=list(support),
            utilities=list(scores),
            known=status in ("recommend", "basis", "learned"),
        )
        return Reading(phrase, refs, state, op)
