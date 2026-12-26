"""Immutable, source-scoped episode graph for a single current utterance.

The learned reader is shared. GraphState belongs to one conversation and
contains typed edges and discourse referents only, never previous messages.
The caller supplies the trusted source id. A source cannot read, correct,
evict or establish pronoun antecedents in another source's partition.
"""

from dataclasses import dataclass, replace

import torch

from .episode_graph_alias import NameLink
from .episode_graph_reader import MODEL, QUERIES, SCHEMA, Reader

MAX_EDGES = 48
MAX_HISTORY = 24
MAX_SOURCES = 16
FOCUS_AGE = 4
HOLD = ("held", "give")


@dataclass(frozen=True)
class Evidence:
    source: str
    turn_id: int
    relation: str
    subject: str
    target: str
    actor: str
    confidence: float
    supersedes: int | None = None


@dataclass(frozen=True)
class Answer:
    relation: str
    subject: str
    value: str
    evidence: tuple[Evidence, ...]
    confidence: float


@dataclass(frozen=True)
class Focus:
    thing: str = ""
    person: str = ""
    site: str = ""
    person_turn: int = -1
    site_turn: int = -1


@dataclass(frozen=True)
class Episode:
    source: str
    turn_id: int = -1
    live: tuple[Evidence, ...] = ()
    history: tuple[Evidence, ...] = ()
    focus: Focus = Focus()
    last_answer: Answer | None = None

    def path(self, entity):
        by_subject = {e.subject: e for e in self.live}
        chain = []
        # Each edge is visited at most once. Mutation rejects cycles below.
        while entity in by_subject:
            edge = by_subject.pop(entity)
            chain.append(edge)
            entity = edge.target
        return tuple(chain)


@dataclass(frozen=True)
class GraphState:
    episodes: tuple[Episode, ...] = ()

    def episode(self, source="user"):
        return next((s for s in self.episodes if s.source == source), Episode(source))

    def updated(self, episode):
        rest = tuple(s for s in self.episodes if s.source != episode.source)
        if len(rest) >= MAX_SOURCES:
            return self
        return GraphState((*rest, episode))


def _answer(episode, relation, subject, confidence):
    path = episode.path(subject)
    if relation == "content":
        path = tuple(e for e in episode.live if e.target == subject and e.relation == "inside")
        if len(path) != 1:
            return None
        value = path[0].subject
    elif not path:
        return None
    elif relation == "where":
        value = path[-1].target
    elif relation == "holder":
        index = next((i for i, e in enumerate(path) if e.relation in HOLD), None)
        if index is None:
            return None
        path = path[: index + 1]
        value = path[-1].target
    elif relation == "container" and path[0].relation == "inside":
        path, value = path[:1], path[0].target
    elif relation == "actor" and path[0].actor:
        path, value = path[:1], path[0].actor
    else:
        return None
    return Answer(relation, subject, value, path, min(confidence, *(e.confidence for e in path)))


class EpisodeGraph:
    def __init__(self, reader, names, threshold=0.82):
        self.reader = reader
        self.names = names
        self.threshold = threshold

    @classmethod
    def load(cls, path=MODEL, **kwargs):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] != SCHEMA:
            raise ValueError("incompatible episode graph checkpoint")
        reader = Reader(data["vocab"])
        reader.load_state_dict(data["model"])
        names = NameLink(data["endings"])
        names.load_state_dict(data["alias"])
        return cls(reader.eval(), names.eval(), **kwargs)

    def _resolve(self, episode, reading, turn, recent_item):
        names = tuple(dict.fromkeys(s for e in episode.live for s in (e.subject, e.target)))
        focus = episode.focus
        resolved = []
        for i, (mention, ref) in enumerate(
            zip((reading.subject, reading.target, reading.actor), reading.refs)
        ):
            if not mention and ref == "name":
                resolved.append("")
                continue
            if ref == "thing" and i == 0 and recent_item:
                name = recent_item
            elif ref == "name":
                name = mention
                if (i == 0 or reading.operation in QUERIES) and mention not in names:
                    aliases = self.names.match(names, mention)
                    if len(aliases) > 1:
                        return None
                    if aliases:
                        name = aliases[0]
            else:
                age = {"person": focus.person_turn, "site": focus.site_turn, "thing": episode.turn_id}[
                    ref
                ]
                name = getattr(focus, ref)
                if not name or turn - age > FOCUS_AGE:
                    return None
            resolved.append(name)
        return tuple(resolved)

    @staticmethod
    def _focus(episode, op, subject, target, actor, turn, answer):
        focus = episode.focus
        is_role = subject == focus.person or any(
            (e.target == subject and e.relation in HOLD) or e.actor == subject for e in episode.live
        )
        if is_role:
            focus = replace(focus, person=subject, person_turn=turn)
        else:
            focus = replace(focus, thing=subject)
        person = target if op in HOLD else actor
        if answer and op in ("actor", "holder"):
            person = answer.value
        if person:
            focus = replace(focus, person=person, person_turn=turn)
        if op == "place":
            focus = replace(focus, site=target, site_turn=turn)
        return focus

    def step(
        self,
        state: GraphState,
        text: str,
        *,
        source: str = "user",
        turn_id: int | None = None,
        recent_item: str | None = None,
    ) -> tuple[GraphState, Answer | None]:
        """Return (new_state, Answer or None). Only grounded queries produce answers.

        The optional provenance id must increase within its source. Duplicate
        or replayed ids are inert. Supply a fresh GraphState on session reset.
        recent_item is a caller-scoped fresh entity name for a pronoun or
        omitted object. It supplies no facts and never replaces named spans.
        """
        if not isinstance(source, str) or not source.strip():
            raise ValueError("a non-empty source id is required")
        if recent_item is not None:
            if not isinstance(recent_item, str) or len(recent_item) > 48:
                raise ValueError("recent_item must be one short item name")
            recent_item = recent_item.strip()
        episode = state.episode(source)
        turn = max(1, episode.turn_id + 1) if turn_id is None else turn_id
        if type(turn) is not int or turn < 0:
            raise ValueError("turn_id must be a nonnegative integer")
        if turn <= episode.turn_id:
            return state, None

        def abstain():
            # Topic changes clear all pronouns. Named facts remain available.
            if not episode.live and not episode.history:
                return state, None
            return state.updated(replace(episode, turn_id=turn, focus=Focus(), last_answer=None)), None

        reading = self.reader.read(text.strip())
        if reading is None or reading.confidence < self.threshold:
            return abstain()
        if reading.operation == "why_evidence":
            previous = episode.last_answer
            if previous is None or turn - episode.turn_id > 2:
                return abstain()
            evidence = replace(
                previous,
                relation="why_evidence",
                confidence=min(previous.confidence, reading.confidence),
            )
            return state.updated(replace(episode, turn_id=turn, last_answer=None)), evidence
        resolved = self._resolve(episode, reading, turn, recent_item)
        if not resolved:
            return abstain()
        subject, target, actor = resolved
        op = reading.operation
        if op == "relay":
            holder = _answer(episode, "holder", subject, reading.confidence)
            # The absent object of a relay must be the one held by
            # the sender. This role constraint disambiguates a pronoun
            # after a question about the previous sender.
            if actor and reading.refs[2] == "person" and holder:
                actor = holder.value
            if actor and (not holder or holder.value != actor):
                return abstain()
            op = "give"
        if op in QUERIES:
            answer = _answer(episode, op, subject, reading.confidence)
            if not answer or (target and target != answer.evidence[0].target):
                return abstain()
        else:
            answer = None
            if target == subject or (actor and actor in (subject, target)):
                return abstain()
            previous = episode.path(subject)
            if op == "deny":
                if not any(e.target == target for e in previous):
                    return abstain()
            elif any(e.target == subject for e in episode.path(target)):
                return abstain()
            live = tuple(e for e in episode.live if e.subject != subject)
            old = previous[0].turn_id if previous else None
            event = Evidence(source, turn, op, subject, target, actor, reading.confidence, old)
            history = episode.history + previous[:1]
            if op == "deny":
                history += (event,)
            else:
                live += (event,)
            episode = replace(episode, live=live[-MAX_EDGES:], history=history[-MAX_HISTORY:])
        focus = self._focus(episode, op, subject, target, actor, turn, answer)
        return state.updated(replace(episode, turn_id=turn, focus=focus, last_answer=answer)), answer
