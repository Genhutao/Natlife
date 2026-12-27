"""Opt-in numeric diary updates controlled by a single current-turn reader.

The previous read path retains its learned verification and category handling.
It may answer a question or abstain. It cannot approve a persistence operation
on behalf of a new reader which did not propose an admissible observation.
"""

from dataclasses import replace

from .occasion_bank import Diary
from .occasion_dialogue import present
from .occasion_verify import Checked
from .trace_context_admission import Admission
from .trace_context_dialogue import class_conflict, dated_conflict
from .trace_context_dialogue import hear as previous_hear
from .trace_context_dialogue import resolve as previous_resolve


def attach(bank, name):
    if any(hasattr(bank, key) for key in ("admission", "shared_reader", "edit_reader")):
        raise ValueError("choose a single admission model")
    bank.admission = Admission.load(name)
    bank.hear = hear
    return bank


def approved(decision):
    item = decision.frame
    if item is None or item.action != decision.act:
        return False
    if item.confidence < (0.96 if item.action == "amend" else 0.94):
        return False
    if item.action != "record":
        return True
    fields = item.attrs()
    return bool("activity" in fields or "food" in fields or len(fields) >= 2)


def clear(bank, diary, day, turn):
    return replace(bank.advance(diary, day, turn), focus=None, previous=0, pending=None), None


def amend(bank, diary, day, turn, decision):
    if (
        not diary
        or not diary.rows
        or day != diary.day
        or turn != diary.turn + 1
        or diary.previous != diary.turn
        or diary.rows[-1].turn != diary.previous
    ):
        return clear(bank, diary, day, turn)
    attrs = decision.frame.attrs()
    if len(attrs) != 1:
        return clear(bank, diary, day, turn)
    (field, replacement), = attrs.items()
    current = diary.rows[-1].get(field)
    if current is None:
        return clear(bank, diary, day, turn)
    actual = bank.decode(current)
    if actual == replacement or (decision.previous and decision.previous != actual):
        return clear(bank, diary, day, turn)
    state, out = bank.step(diary, None, day, turn, parsed=decision.frame)
    if out is None:
        return state, None
    new = state.rows[-1].get(field)
    if (
        out.status != "amend"
        or len(state.rows) != len(diary.rows)
        or not new
        or new.witnesses != (turn,)
        or new.old != current.witnesses
        or not set(new.old).issubset(out.displaced)
    ):
        raise ValueError("change lacks a displaced source")
    return state, out


def alternative(bank, diary, day, turn, text, item, background):
    """Ask using the same event store and learned multi-entrance search."""
    attrs = item.attrs()
    if "food" in attrs and getattr(bank, "hint", None) is not None:
        hint = bank.hint.infer(text)
        if hint and hint.mode == "general":
            return None
    if getattr(bank, "verify", None) is not None:
        verdict = bank.verify.infer(text)
        if verdict and (
            verdict.act == "check" or (
                verdict.act == "block" and verdict.confidence >= 0.94
                and item.target not in ("activity", "feeling") and "activity" not in attrs
            )
        ):
            return None
    current = bank.advance(diary, day, turn)
    try:
        values = bank.unpack(item, day, turn, False)
    except ValueError:
        return None
    focus = bank.question(current, item, values)
    if focus is None or dated_conflict(bank, text, focus) or class_conflict(bank, text, focus):
        return None
    return bank.answer(current, focus, budget=1 if background else 12)


def resolve(bank, diary, text, day, turn, *, background=False):
    if not hasattr(bank, "admission"):
        return previous_resolve(bank, diary, text, day, turn, background=background)
    decision = bank.admission.read(text)
    item = decision.frame if approved(decision) else None
    if decision.act == "amend":
        if item is None:
            return clear(bank, diary, day, turn)
        return amend(bank, diary, day, turn, decision)
    if item and item.action == "record":
        return bank.step(diary, None, day, turn, parsed=item)
    # The diary is immutable. No subsequent reader can return a new event
    # without permission from the admission model, even on low confidence.
    fallback = previous_resolve(bank, diary, text, day, turn, background=background)
    state, out = fallback
    if out and out.status in ("record", "append", "amend"):
        fallback = clear(bank, diary, day, turn)
        state, out = fallback
    if item and item.action in ("query", "habit") and not isinstance(out, Checked):
        if not out or (
            out.status == "missing" and state.focus
            and (state.focus.target != item.target or state.focus.habit != (item.action == "habit"))
        ):
            result = alternative(bank, diary, day, turn, text, item, background)
            if result is not None:
                return result
    return fallback


def hear(bank, diary, text, day, turn, *, available=True, forget=False, background=False):
    if not available or not hasattr(bank, "admission"):
        return previous_hear(
            bank, diary, text, day, turn, available=available, forget=forget, background=background
        )
    state, out = resolve(bank, Diary() if forget else diary, text, day, turn, background=background)
    if not background and state.pending:
        state = replace(state, pending=None)
    return state, present(bank, state, out)
