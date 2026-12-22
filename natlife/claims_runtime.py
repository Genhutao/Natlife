"""Short lived, branch-safe evidence with neural event and time semantics.

Values can share a key without sharing a truth status. A speaker, a guess or
a rehearsal cannot become direct support by repetition. No turn text is kept.
"""

from dataclasses import dataclass

from .claims import FACT, RELATIONS, STORED, TOPICS, ClaimReader
from .claims_dynamics import Dynamics, Evidence, judge
from .claims_voice import Voice

LIMIT = 24
FOCUS = 3


@dataclass(frozen=True)
class Ledger:
    rows: tuple = ()
    focus: tuple = ()
    pointed: int = 0
    anchor: int = 0
    day: int = 0

    def live(self, turn, day):
        if day != self.day or self.pointed >= turn:
            return Ledger(day=day)
        rows = tuple(e for e in self.rows if 0 < turn - e.turn <= LIMIT and e.day == day)
        if turn - self.pointed > FOCUS:
            return Ledger(rows=rows, day=day)
        return Ledger(rows, self.focus, self.pointed, self.anchor, day)


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    confidence: float
    action: str
    status: str
    views: tuple
    known: bool
    committed: bool
    conflict: bool

    def report(self):
        return dict(
            action=self.action,
            status=self.status,
            views=list(self.views),
            known=self.known,
            conflict=self.conflict,
            committed=self.committed,
            confidence=self.confidence,
        )


def target(key):
    who, subject, relation = key
    owner = {"user": "你", "agent": "我"}.get(who, subject)
    return owner + "的" + TOPICS[RELATIONS.index(relation)]


def _key(state, event, turn):
    who, subject, rel = event.key
    if who == "agent" or (rel == "name" and who == "user"):
        # Personal identity belongs to the stable self/partner schema.
        return None
    if who == "implicit":
        if not state.focus or (rel == "implicit" and turn - state.pointed != 1):
            return None
        who, subject, r = state.focus
        if rel == "implicit":
            rel = r
        elif rel != r:
            return None
    elif rel == "implicit":
        if not state.focus:
            return None
        rel = state.focus[-1]
    return who, subject, rel


def unique(rows):
    return tuple(dict.fromkeys(i for e in rows for i in e.refs()))


def decide(event, current, before, seen):
    """Project live evidence onto a typed speech act and supported referents.

    Only the time model evaluates suppression. This projection cannot change
    evidence, validate an unconfirmed assertion, or query the user's input.
    """

    def collect(*views):
        return [x.record for x in seen if x.status in views]

    facts = [r for r in collect("attributed", "established") if r.mode in FACT]
    negative = collect("negative")
    ideas = collect("hypothetical", "speculative")
    reports = collect("hearsay")
    possibilities = collect("hypothetical", "speculative", "hearsay", "believed")
    values = list(dict.fromkeys(r.value for r in facts))
    conflict = len(values) > 1
    known = len(values) == 1
    supported = [e for e in facts if e.value == values[-1]] if facts else []
    action = event.action

    def say(kind, rows=(), v="", w="", k=""):
        return kind, rows, dict(V=v, W=w, K=k), known, conflict

    if action == "withdraw":
        return say("removed", (*before[-1:], current))
    if action == "assumed":
        if not ideas:
            return say("no_guess")
        r = ideas[-1]
        return say("previous_hypothesis" if r.mode == "conditional" else "guess", [r], r.value)
    if action == "source":
        if not reports or not reports[-1].speaker:
            return say("no_source", reports[-1:])
        r = reports[-1]
        return say("who", [r], k=r.speaker)
    if action in ("report", "guess", "conditional"):
        r = current
        if known:
            if values[0] != r.value:
                return say("different", (*supported, r), values[0], r.value)
            return say("basis_user", (*supported, r), values[0])
        if action == "report":
            return say("named_rumor" if r.speaker else "rumor", [r], r.value, k=r.speaker)
        return say("hypothesis" if action == "conditional" else "guess", [r], r.value)
    if conflict:
        return say("conflict", [e for e in facts if e.value in values[-2:]], values[-2], values[-1])
    if known:
        value = values[0]
        last = facts[-1]
        if action == "corrected":
            prev = [r for r in before if r.mode in FACT and r.value != value]
            if prev:
                return say("change_from", [prev[-1], current], value, prev[-1].value)
            return say("change", supported, value)
        if action == "verified":
            return say("checked", supported, value)
        if action == "statement":
            return say("supported" if len(supported) > 1 else "put", supported, value)
        if action == "test":
            return say("test_yes" if value == event.value else "test_no", supported, value, event.value)
        if action == "deny":
            return say("different", (*supported, current), value, event.value)
        if action == "basis":
            if possibilities:
                r = possibilities[-1]
                if r.mode == "conditional" and r.turn < last.turn:
                    return say(
                        "same_guess" if r.value == value else "context", (*supported, r), value, r.value
                    )
                if r.value != value:
                    return say("different", (*supported, r), value, r.value)
            return say("basis_checked" if last.mode == "verified" else "basis_user", supported, value)
        return say("supported" if len(supported) > 1 else "known", supported, value)
    if action == "test" and not any(r.value == event.value for r in negative):
        return say("unverified_test", [r for r in possibilities if r.value == event.value], event.value)
    if negative:
        r = negative[-1]
        return say("denied", [r], r.value)
    if possibilities:
        r = possibilities[-1]
        kind = {
            "conditional": "hypothesis",
            "report": "named_rumor" if r.speaker else "rumor",
            "guess": "guess",
            "belief": "belief",
        }[r.mode]
        return say(
            kind,
            [s for s in possibilities if (s.value, s.mode, s.speaker) == (r.value, r.mode, r.speaker)],
            r.value,
            k=r.speaker,
        )
    return say(
        "missing_reason" if action == "basis" else "not_enough" if seen else "missing",
        collect("withdrawn")[-1:],
    )


@dataclass
class Claims:
    reader: object
    temporal: object
    voice: object

    @classmethod
    def load(cls, name="n1_claims_v2"):
        return cls(ClaimReader.load(name), Dynamics.load(), Voice.load())

    def step(self, state, text, turn, day, *, without="", variant=0):
        if not text or len(text) > 94:
            return state, None
        event = self.reader.parse([text])[0]
        if not event.usable:
            return state, None
        trace = Ledger(day=day) if without == "memory" or state is None else state.live(turn, day)
        key = _key(trace, event, turn)
        if key is None:
            return state, None
        implicit = "implicit" in (event.person, event.relation)
        refs = (trace.anchor,) if implicit and trace.anchor else ()
        before = tuple(r for r in trace.rows if r.key == key)
        rows = trace.rows
        current = None
        if event.action in STORED:
            current = Evidence(
                key, event.value, event.action, turn, day, event.speaker, antecedents=refs
            )
            rows = (*rows, current)[-LIMIT:]
        seen = judge(self.temporal, [r for r in rows if r.key == key])
        strength = min([event.binding, event.confidence, *(x.strength for x in seen)])
        if strength < 0.55:
            return state, None
        if event.action == "corrected" and before:
            active = judge(self.temporal, before)
            before = tuple(x.record for x in active if x.status in ("established", "attributed"))
        kind, supports, fields, known, conflict = decide(event, current, before, seen)
        source = unique(supports) or refs
        if not source and event.action == "basis" and key == trace.focus and trace.anchor:
            source = (trace.anchor,)
        if not source and event.action == "missing":
            source = (turn,)
        out = Reading(
            self.voice.utter(kind, variant, T=target(key), **fields),
            source,
            strength,
            event.action,
            kind,
            tuple(x.status for x in seen),
            known,
            current is not None,
            conflict,
        )
        return Ledger(
            rows, key, turn, trace.anchor if implicit and key == trace.focus else turn, day
        ), out
