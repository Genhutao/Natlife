"""Opt-in read for recurring and dated experiences before regular diary dispatch."""

from dataclasses import replace

from .occasion_bank import Diary
from .occasion_dialogue import hear as ordinary_hear
from .occasion_dialogue import present
from .occasion_dialogue import resolve as ordinary_resolve
from .trace_context_reader import interpret


def dated_conflict(bank, text, focus):
    """Do not silently drop an independently confirmed occurrence date."""
    if not focus or not focus.habit or getattr(bank, "clause", None) is None:
        return False
    first = bank.reader.read(text)
    if (
        first is None
        or first.action != "query"
        or first.target != focus.target
        or first.days_ago < 0
        or first.confidence < 0.90
    ):
        return False
    second = bank.clause.read(text)
    if second is None or second.confidence < 0.90:
        return False
    fields = ("action", "target", "days_ago", "period", "weather", "words")
    return all(getattr(first, key) == getattr(second, key) for key in fields)


def class_conflict(bank, text, focus):
    """A learned class operand cannot be narrowed to a literal by a span-only head."""
    if not focus or focus.habit or getattr(bank, "verify", None) is None:
        return False
    if not any(c.field == "food" for c in focus.anchors):
        return False
    verified = bank.verify.infer(text)
    return bool(
        verified
        and verified.reliable
        and verified.act == "ask"
        and verified.target == focus.target
        and verified.food not in ("none", "exact")
    )


def read(bank, diary, text, day, turn, background):
    if getattr(bank, "context_reader", None) is None:
        return None
    current = bank.advance(diary, day, turn)
    proposed = interpret(bank, current, text, 1 if background else 12)
    if proposed is not None:
        focus = proposed[0].focus
        if dated_conflict(bank, text, focus) or class_conflict(bank, text, focus):
            return None
    return proposed


def resolve(bank, diary, text, day, turn, *, background=False):
    proposed = read(bank, diary, text, day, turn, background)
    if proposed is not None:
        return proposed
    return ordinary_resolve(bank, diary, text, day, turn, background=background)


def hear(bank, diary, text, day, turn, *, available=True, forget=False, background=False):
    if available:
        candidate = read(bank, Diary() if forget else diary, text, day, turn, background)
        if candidate is not None:
            state, out = candidate
            if not background and state.pending:
                state = replace(state, pending=None)
            return state, present(bank, state, out)
    return ordinary_hear(
        bank, diary, text, day, turn, available=available, forget=forget, background=background
    )
