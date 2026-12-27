"""Provenance follow-up over the previous accepted recall, without answer text.

The short pointer owns no memory rows. A new answer must still be supported
by the current live cells, or by a fresh read of the slow projection with the
same witnesses. An idle read is invisible until it actually speaks.
"""

from dataclasses import dataclass, replace
from datetime import date
from hashlib import blake2s

from .occasion_dialogue import NAMES
from .word_use_session import Proposal


@dataclass(frozen=True)
class Basis:
    day: int
    turn: int
    kind: str
    refs: tuple
    target: str
    trace: tuple = ()
    episode: int = 0
    key: tuple = ()
    receipt: bytes = b""


def resolve(c, pointer):
    try:
        if pointer.kind in ("event", "habit"):
            return recollection(c, pointer)
        return testimony(c, pointer)
    except (ValueError, OverflowError):
        # An undecodable or expired projection cannot verify a prior answer.
        return None


def signature(evidence):
    # A short-lived comparison key. It must never be used to look up a value.
    kind, fields, names = evidence
    return blake2s(repr((kind, sorted(fields.items()), names)).encode(), digest_size=16).digest()


def bind(c, pointer):
    evidence = resolve(c, pointer)
    if evidence:
        return replace(pointer, receipt=signature(evidence))


def after(c, out, day, *, forget=False):
    previous = getattr(c, "recall_basis", None)
    if forget or out.get("corrected") or c.active_role != "none":
        return
    if out.get("tick") and not out.get("text"):
        return previous if previous and previous.day == day and previous.turn == c.turn else None
    if not (out.get("outgoing") and out.get("text") and out.get("ended")):
        return
    op = out.get("operation") or {}
    refs = tuple(out.get("sources") or ())
    if not refs or any(type(i) is not int or not 0 < i < c.turn for i in refs):
        return
    if out.get("style") == "occasion" and op.get("event") == "answer":
        diary = c.diary
        frame = diary and diary.focus
        trace = tuple((field, tuple(numbers)) for field, numbers in op.get("trace", ()))
        if (
            not frame or day != diary.day or frame.turn != c.turn or frame.day != day
            or frame.target != op.get("field") or not trace or frame.target not in dict(trace)
            or set(refs) != {i for _, numbers in trace for i in numbers}
        ):
            return
        return bind(c, Basis(day, c.turn, "habit" if frame.habit else "event", refs,
                             frame.target, trace, frame.episode))
    if out.get("style") == "place" and not op.get("committed") and not op.get("conflict"):
        state = c.place_state
        kind = op.get("status")
        if (not state or state.day != day or state.pointed != c.turn or not state.focus
                or kind not in ("confirmed", "rumour", "hearsay", "closest", "source")):
            return
        return bind(c, Basis(day, c.turn, kind, refs, "place", key=state.focus))


def decoded(bank, cell, today):
    value = bank.decode(cell)
    if cell.field == "day":
        when = int(value)
        age = today - when
        return ("今天", "昨天", "前天")[age] if 0 <= age < 3 else date.fromordinal(when).isoformat()
    return value


def occurrences(diary, focus, trace):
    """Read dates of the exact supports returned by the slow projection.

    A source number can witness an amendment to multiple fields. Never count
    a turn as a day or count duplicate entries in intersecting patterns.
    """
    requested = {a.address for a in focus.anchors}
    targets = set(trace[focus.target])
    dates = {}
    for p in diary.habits:
        if p.field != focus.target:
            continue
        for w in p.support:
            if not requested.issubset(dict(w.conditions)):
                continue
            for number in set(w.sources) & targets:
                if dates.setdefault(number, w.day) != w.day:
                    return ()
    if set(dates) != targets:
        return ()
    return tuple(sorted(set(dates.values())))


def recollection(c, pointer):
    diary = c.diary
    focus = diary and diary.focus
    bank = c.system.occasions
    if (
        not focus or not bank or focus.day != pointer.day or diary.day != pointer.day
        or focus.turn != pointer.turn or focus.target != pointer.target or diary.pending
        or focus.episode != pointer.episode or focus.habit != (pointer.kind == "habit")
    ):
        return
    trace = dict(pointer.trace)
    refs = set(pointer.refs)
    if not refs or set(i for nums in trace.values() for i in nums) != refs:
        return
    if focus.habit:
        answer = bank.retrieve(diary, focus)
        if answer.status != "answer" or answer.sources != pointer.refs or answer.trace != pointer.trace:
            return
        value = answer.value
        anchors = [cell for cell in focus.anchors if cell.field in trace]
    else:
        row = next((r for r in diary.rows if r.turn == pointer.episode), None)
        if not row or bank.retained((row,), pointer.day, pointer.turn + 1)[0] < 0.16:
            return
        for name, numbers in trace.items():
            cell = row.get(name)
            if not cell or tuple(cell.witnesses) != numbers or any(i in cell.old for i in refs):
                return
        target = row.get(pointer.target)
        if not target or pointer.target not in trace:
            return
        value = decoded(bank, target, pointer.day)
        anchors = []
        for a in focus.anchors:
            old = row.get(a.field)
            if not old or a.address != old.address:
                return
            if a.field in trace or (len(trace) == 1 and set(old.witnesses).issubset(refs)):
                anchors.append(old)
    clues = []
    for cell in anchors:
        if cell.field not in NAMES or cell.field.endswith("_family"):
            continue
        token = decoded(bank, cell, pointer.day)
        if token and token not in clues and token != value:
            clues.append(token)
    if not clues or not value:
        return
    cue = "、".join(clues[:4])
    if focus.habit:
        days = occurrences(diary, focus, trace)
        if len(days) < 3 or days[-1] > pointer.day:
            return
        dates = "、".join(date.fromordinal(d).isoformat() for d in days)
        cue += f"（{dates}）"
    return pointer.kind, dict(C=cue, V=value), tuple(trace)


def testimony(c, pointer):
    state = c.place_state
    if (not state or state.day != pointer.day or state.pointed != pointer.turn
            or state.focus != pointer.key or len(pointer.key) != 3):
        return
    rows = tuple(r for r in state.rows if r.key == pointer.key and r.turn in pointer.refs)
    if {r.turn for r in rows} != set(pointer.refs) or any(r.day != pointer.day for r in rows):
        return
    locations = {r.value for r in rows}
    if len(locations) != 1:
        return
    slots = dict(X=pointer.key[1], V=rows[0].value)
    if pointer.kind == "confirmed" and all(r.mode == "verified" and not r.chain for r in rows):
        # A named third party's inspection is not an inspection by the user.
        if all(r.observer == "我" for r in rows):
            return "verified", slots, ("place",)
    if pointer.kind in ("rumour", "hearsay") and all(r.mode == "report" for r in rows):
        return "reported", slots, ("place",)
    if pointer.kind in ("closest", "source") and all(r.chain for r in rows):
        which = -1 if pointer.kind == "closest" else 0
        people = tuple(dict.fromkeys(r.chain[which] for r in rows))
        if any(p in ("你", "我") for p in people):
            return
        return "source", dict(X=slots["X"], S="、".join(people)), ("place", "source")


def propose(c, text, day, variant):
    pointer = getattr(c, "recall_basis", None)
    reader = getattr(c.system, "basis_reader", None)
    voice = getattr(c.system, "grounded_voice", None)
    if (
        not reader or not voice or not pointer or not 0 < len(text) <= 94
        or day != pointer.day or pointer.turn != c.turn or c.active_role != "none"
        or c.suspended or c.delayed or c.simulation is not None or c.floor_action not in ("pass", "single")
    ):
        return
    score = reader.requests(text)
    if score < 0.94:
        return
    evidence = resolve(c, pointer)
    if not evidence or not pointer.receipt or signature(evidence) != pointer.receipt:
        return
    kind, fields, names = evidence
    line = voice.speak(kind, variant, **fields)
    if not line:
        return
    return Proposal(line, pointer.refs, dict(
        event="word_use", intent="recall_basis", move=kind, origin=pointer.turn,
        fields=names, confidence=round(score, 6), committed=False, performed=False,
    ))
