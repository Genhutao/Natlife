"""Read current cues, update typed L1 quantities, and project independently verified results."""

from dataclasses import dataclass

from .quantity_digits import parse_number, spell
from .quantity_machine import Machine
from .quantity_net import QuantityReader, read

SIGNS = {"plus": "+", "minus": "-", "times": "×", "split": "÷"}
WINDOW = 14
CAPACITY = 10


def trace(*sources):
    return tuple(dict.fromkeys(turn for seq in sources for turn in seq))


@dataclass(frozen=True)
class Fact:
    owner: str
    item: str
    unit: str
    value: int
    origins: tuple
    equation: str = ""

    @property
    def key(self):
        return (self.owner, self.item, self.unit)


@dataclass(frozen=True)
class State:
    day: int = 0
    turn: int = 0
    facts: tuple = ()
    note: str = ""
    note_source: int = 0

    def advance(self, day, turn):
        if self.day != day or turn <= self.turn:
            return State(day, turn)
        live = tuple(f for f in self.facts if turn - f.origins[0] <= WINDOW)
        keep = turn - self.note_source <= WINDOW
        return State(day, turn, live, self.note if keep else "", self.note_source if keep else 0)

    def record(self, *facts):
        removed = {f.key for f in facts}
        keep = tuple(f for f in self.facts if f.key not in removed)
        return State(self.day, self.turn, (keep + facts)[-CAPACITY:], self.note, self.note_source)

    def select(self, owner, item, unit, focus=True):
        candidates = [
            f
            for f in self.facts
            if (not owner or f.owner == owner)
            and (not item or f.item == item)
            and (not unit or f.unit == unit)
        ]
        if not item and not owner:
            if not focus:
                return None, False
            # A deictic cue may read only the most recently active compatible fact.
            if candidates and self.turn - candidates[-1].origins[-1] <= 4:
                return candidates[-1], False
            return None, False
        if len(candidates) > 1:
            return None, True
        return (candidates[0] if candidates else None), False


@dataclass(frozen=True)
class Result:
    text: str
    sources: tuple
    event: object
    action: str
    verified: bool = False
    committed: bool = False

    def report(self):
        return {
            "confidence": round(min(self.event.probability, self.event.alignment), 5),
            "op": self.event.op,
            "mode": self.event.mode,
            "form": self.event.form,
            "action": self.action,
            "verified": self.verified,
            "committed": self.committed,
            "sources": list(self.sources),
        }


class Quantities:
    def __init__(self, reader, machine):
        self.reader = reader
        self.machine = machine

    @classmethod
    def load(cls, name="n1_quantity", machine="n1_quantity_machine"):
        return cls(QuantityReader.load(name), Machine.load(machine))

    def step(self, state, text, turn, day, without="", variant=0):
        event = read(self.reader, [text])[0] if 0 < len(text) <= 90 else None
        return self.apply(state, event, turn, day, without, variant)

    def apply(self, state, event, turn, day, without="", variant=0):
        if state is None or without == "memory":
            state = State()
        state = state.advance(day, turn)
        if event is None or event.op == "none" or event.probability < 0.80 or event.alignment < 0.50:
            return state, None
        a, b, item, owner, other, unit, note = event.fields
        op, mode, form = event.op, event.mode, event.form
        origins = (turn,)

        def reply(view, verified=False, committed=False, **values):
            text = self.machine.render(view, variant, **values)
            return state, Result(text, origins, event, view, verified, committed)

        if op == "note":
            if note and not any((a, b, item, owner, other, unit)) and mode == "event":
                state = State(day, turn, state.facts, note, turn)
            return state, None
        if op == "recall":
            if any(event.fields) or not state.note:
                return state, None
            origins = (state.note_source, turn)
            return reply("recall", N=state.note)
        if note:
            return state, None
        if op == "unknown":
            return reply("unknown") if a and item and unit else (state, None)

        x = parse_number(a) if a else None
        y = parse_number(b) if b else None
        if (a and x is None) or (b and y is None):
            return state, None
        # Type checks reject implausible or partial semantic projections; no textual routing.
        if op != "ask" and x is None:
            return state, None
        if mode == "calculation" and (op not in SIGNS or y is None or any((unit, owner, item, other))):
            return state, None
        if mode != "calculation" and op != "ask" and not unit:
            return state, None
        if op in ("send", "receive") and (not owner or not other or owner == other or b):
            return state, None
        if other and op not in ("send", "receive"):
            return state, None

        def solve(kind, left, right):
            val = self.machine.compute(kind, left, right)
            return val, f"{left}{SIGNS[kind]}{right}={val}" if val is not None else ""

        def answer(fact, commit=False):
            nonlocal state
            if form == "chinese" and not -9999 <= fact.value <= 9999:
                return state, None
            if form == "equation" and not fact.equation:
                return state, None
            if commit:
                state = state.record(fact)
            value = str(fact.value)
            if form in ("digits", "equation", "chinese"):
                if form == "chinese":
                    value = ("负" if fact.value < 0 else "") + spell(abs(fact.value))
                if form == "equation":
                    value = fact.equation
                return reply("value", True, commit, V=value)
            if form == "store":
                return reply("record", True, commit, V=value, U=fact.unit, I=fact.item)
            return reply(
                "hypothesis" if mode == "hypothesis" else "total", True, commit, V=value, U=fact.unit
            )

        if op == "ask":
            if a or b or mode != "event" or form == "store":
                return state, None
            fact, amb = state.select(owner, item, unit, without != "focus")
            if not fact and not amb and bool(item) != bool(owner):
                # Surface forms can denote an owner or a counted object.
                # Accept a role inversion only when the normal address is empty
                # and a unique stored key matches the other typed slot.
                fact, amb = state.select(item, owner, unit)
            if fact is None:
                if not state.facts and not (item and unit):
                    return state, None
                return reply("ambiguous" if amb else "unknown")
            origins = trace(fact.origins, (turn,))
            return answer(fact)
        if op == "set":
            if y is not None or not item:
                return state, None
            fact = Fact(owner, item, unit, x, origins)
            return answer(fact, mode == "event")
        if op in ("send", "receive"):
            first, amb = state.select(owner, item, unit)
            second, amb2 = state.select(other, item or (first.item if first else ""), unit)
            if amb or amb2:
                return reply("ambiguous")
            if not (first or second):
                return reply("unknown")
            if not first:
                first, _ = state.select(owner, second.item, unit)
            debit, credit = (first, second) if op == "send" else (second, first)
            changes = {}
            for entry, kind in ((debit, "minus"), (credit, "plus")):
                if entry is None:
                    continue
                result, eq = solve(kind, entry.value, x)
                origins = trace(entry.origins, (turn,))
                if result is None:
                    return reply("unknown")
                if result < 0:
                    return reply("impossible")
                changes[entry.owner] = Fact(entry.owner, entry.item, entry.unit, result, origins, eq)
            committed = mode == "event"
            if committed:
                state = state.record(*changes.values())
            if form == "store":
                origins = trace(*(f.origins[:-1] for f in changes.values()), (turn,))
                return reply("transfer", True, committed)
            if first is None:
                origins = (turn,)
                return reply("unknown", committed=committed)
            origins = changes[owner].origins
            new_state, view = answer(changes[owner])
            if view and committed:
                view = Result(view.text, view.sources, event, view.action, True, True)
            return new_state, view
        if op not in SIGNS:
            return state, None
        if y is None:
            if op not in ("plus", "minus"):
                return state, None
            previous, amb = state.select(owner, item, unit, without != "focus")
            if previous is None:
                if form == "store" and not state.facts:
                    return state, None
                return reply("ambiguous" if amb else "unknown")
            origins = trace(previous.origins, (turn,))
            x, y = previous.value, x
            owner, item = previous.owner, previous.item
        elif not item and mode != "calculation":
            return state, None
        if op == "split":
            if not y:
                return reply("indeterminate")
            if x % y:
                return reply("inexact")
        value, eq = solve(op, x, y)
        if value is None:
            return reply("unknown")
        if value < 0 and mode != "calculation":
            return reply("impossible")
        fact = Fact(owner, item, unit, value, origins, eq)
        return answer(fact, mode == "event" and op != "split")
