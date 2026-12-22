"""Bounded, session-local intentions and obstacles. No storage of complete turns.

These observations are kept separate from facts and from long-term experience.
The encoder never receives earlier conversation text. It predicts the operation,
address and spans. The write implementation only interprets that typed output.
"""

from dataclasses import dataclass, replace
from math import isfinite

import torch

from .situational_net import (
    ACTIONS,
    MAX_AGE,
    MAX_INPUT,
    MAX_RECORDS,
    MAX_SPAN,
    ROUTES,
    SituationNet,
    candidates,
)
from .verbatim import encode

READS = frozenset(("ask_goal", "ask_limit", "ask_both"))
MAX_LIMITS = 2


@dataclass(frozen=True)
class Detail:
    value: str
    turn: int
    confidence: float


@dataclass(frozen=True)
class Task:
    index: int
    goal: Detail
    limits: tuple[Detail, ...] = ()
    last: int = 0
    cleared: int = 0


@dataclass(frozen=True)
class Situation:
    day: int = 0
    turn: int = 0
    serial: int = 0
    focus: int = 0
    entries: tuple[Task, ...] = ()

    def advance(self, turn, day):
        if turn <= self.turn or day < self.day:
            raise ValueError("situation cannot accept duplicate or out-of-order events")
        if day != self.day or turn - self.turn > MAX_AGE:
            return Situation(day, turn)
        entries = tuple(t for t in self.entries if turn - t.last <= MAX_AGE)
        focus = self.focus if any(t.index == self.focus for t in entries) else 0
        return replace(self, turn=turn, entries=entries, focus=focus)


@dataclass(frozen=True)
class Observation:
    action: str
    route: str
    goal: str
    constraint: str
    confidence: float
    span_confidence: float


@dataclass(frozen=True)
class Reading:
    action: str
    route: str
    goal: str
    constraint: str
    sources: tuple[int, ...]
    confidence: float
    known: bool
    address: int
    committed: bool = False
    cleared: bool = False

    @property
    def text(self):
        """Only project values from a supported read. Writes never produce a reply here."""
        if not self.known or self.action not in READS:
            return ""
        if self.action == "ask_goal":
            return self.goal
        if self.action == "ask_limit":
            return self.constraint
        return "，".join((self.goal, self.constraint))

    def report(self):
        return dict(
            operation="situation",
            action=self.action,
            route=self.route,
            address=self.address,
            sources=list(self.sources),
            confidence=round(self.confidence, 6),
            known=self.known,
            committed=self.committed,
            cleared=self.cleared,
        )


def _extract(text, indices):
    pieces = []
    previous = 0
    for begin, end in zip(indices[::2], indices[1::2], strict=True):
        if begin == end == 0:
            pieces.append("")
        elif previous < begin <= end <= len(text) and end - begin < MAX_SPAN:
            pieces.append(text[begin - 1 : end])
            previous = end
        else:
            return None
    return tuple(pieces)


def _valid(action, route, goal, limit):
    if action == "pass":
        return False
    if action == "plan":
        return route == "focus" and bool(goal)
    if action == "revise":
        return route == "focus" and bool(goal) and not limit
    return (route == "named") == bool(goal) and bool(limit) == (action in ("add", "limit"))


def _reading(obs, task, score, *, written=False):
    if task is None:
        return Reading(obs.action, obs.route, "", "", (), score, False, 0)
    wants_goal = obs.action == "ask_goal"
    limits = () if wants_goal else task.limits
    pieces = (task.goal, *limits)
    turns = tuple(dict.fromkeys(e.turn for e in pieces))
    revoked = task.cleared and not wants_goal
    if revoked:
        turns = tuple(dict.fromkeys((*turns, task.cleared)))
    confidence = min(score, *(e.confidence for e in pieces))
    return Reading(
        obs.action,
        obs.route,
        task.goal.value,
        "、".join(x.value for x in limits),
        turns,
        confidence,
        wants_goal or bool(limits) or written,
        task.index,
        written,
        bool(revoked),
    )


class Situational:
    def __init__(self, net, *, min_confidence=0.79, min_span=0.55, min_binding=0.78):
        self.net = net.eval()
        self.min_confidence = min_confidence
        self.min_span = min_span
        self.min_binding = min_binding

    @classmethod
    def load(cls, name="n1_situational", **kwargs):
        return cls(SituationNet.load(name), **kwargs)

    @torch.inference_mode()
    def parse(self, texts):
        output = [None] * len(texts)
        valid = [i for i, text in enumerate(texts) if text and len(text) <= MAX_INPUT]
        if not valid:
            return output
        heads = self.net(encode([texts[i] for i in valid]))
        (a, op), (b, ref), (p, offsets) = [group.softmax(-1).max(-1) for group in heads]
        for j, i in enumerate(valid):
            action = ACTIONS[int(op[j])]
            route = ROUTES[int(ref[j])]
            confidence = min(float(a[j]), float(b[j]))
            span = float(p[j].min())
            spans = _extract(texts[i], offsets[j].tolist())
            if (
                spans is None
                or not isfinite(confidence + span)
                or confidence < self.min_confidence
                or span < self.min_span
            ):
                continue
            if _valid(action, route, *spans):
                output[i] = Observation(action, route, *spans, confidence, span)
        return output

    @torch.inference_mode()
    def bind(self, trace, obs, *, without=""):
        keys = [(e.index, e.goal.value) for e in trace.entries]
        memory = candidates(
            keys,
            0 if without == "focus" else trace.focus,
            obs.goal if obs.route == "named" and without != "key" else "",
        )
        code = torch.zeros(1, len(ROUTES))
        code[0, ROUTES.index(obs.route)] = 1.0
        distribution = self.net.score(code, torch.tensor([memory])).softmax(-1)
        conf, address = distribution[0].max(0)
        pos = int(address)
        if (
            not pos
            or pos > len(trace.entries)
            or not isfinite(float(conf))
            or float(conf) < self.min_binding
        ):
            return None, float(conf)
        return trace.entries[pos - 1], float(conf)

    def apply(self, state, obs, turn, day, *, without=""):
        if state is None or without == "memory":
            state = Situation()
        trace = state.advance(turn, day)
        if obs is None:
            return trace, None
        if (
            obs.action not in ACTIONS
            or obs.route not in ROUTES
            or not _valid(obs.action, obs.route, obs.goal, obs.constraint)
            or max(len(obs.goal), len(obs.constraint)) > MAX_SPAN
            or not self.min_confidence <= obs.confidence <= 1.0
            or not self.min_span <= obs.span_confidence <= 1.0
        ):
            return trace, None
        score = min(obs.confidence, obs.span_confidence)
        if obs.action == "plan":
            serial = trace.serial + 1
            goal = Detail(obs.goal, turn, score)
            limits = (Detail(obs.constraint, turn, score),) if obs.constraint else ()
            task = Task(serial, goal, limits, turn)
            return (
                replace(
                    trace, entries=(*trace.entries, task)[-MAX_RECORDS:], serial=serial, focus=serial
                ),
                _reading(obs, task, score, written=True),
            )
        task, binding = self.bind(trace, obs, without=without)
        score = min(score, binding)
        if task is None:
            return trace, _reading(obs, None, score) if obs.action in READS else None
        if obs.action in READS:
            return replace(trace, focus=task.index), _reading(obs, task, score)
        if obs.action == "cancel":
            records = tuple(t for t in trace.entries if t.index != task.index)
            active = 0 if trace.focus == task.index else trace.focus
            reading = Reading(
                obs.action,
                obs.route,
                "",
                "",
                (task.goal.turn, turn),
                score,
                False,
                task.index,
                True,
                True,
            )
            return replace(trace, entries=records, focus=active), reading
        if obs.action == "lift":
            fresh = replace(task, limits=(), last=turn, cleared=turn)
        elif obs.action == "revise":
            fresh = Task(task.index, Detail(obs.goal, turn, score), (), turn)
        elif obs.action in ("add", "limit"):
            earlier = task.limits if obs.action == "add" else ()
            limits = (*earlier, Detail(obs.constraint, turn, score))[-MAX_LIMITS:]
            fresh = replace(task, limits=limits, last=turn, cleared=0)
        else:
            raise ValueError("unexpected situational edit")
        records = tuple(fresh if t.index == task.index else t for t in trace.entries)
        return replace(trace, entries=records, focus=fresh.index), _reading(
            obs, fresh, score, written=True
        )

    def step(self, state, text, turn, day, *, without=""):
        observation = self.parse([text])[0]
        return self.apply(state, observation, turn, day, without=without)
