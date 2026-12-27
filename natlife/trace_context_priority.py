"""Conservative fact proposal for preference-route arbitration.

This module has no trainable weights and never invents an event. It returns a
state only when two existing event readers agree and the normal diary path
actually admits the current self-report.
"""

from __future__ import annotations

import re

from .occasion_dialogue import Recall
from .trace_context_dialogue import hear as context_hear

LIMIT = 56
GROUNDED = ("person", "place", "food")


def _frame(reader, text):
    try:
        item = reader.read(text)
    except (AttributeError, RuntimeError, ValueError, TypeError):
        return None
    if item is None or getattr(item, "action", None) != "record":
        return None
    words = tuple(getattr(item, "words", ()))
    if len(words) != 5 or any(not words[i] for i in range(3)):
        return None
    if float(getattr(item, "confidence", 0.0)) < 0.90:
        return None
    return item


def _blocked(bank, text):
    # The two event heads are intentionally permissive about scope. These
    # operators belong to the preference/quotation/negation routes and must
    # never be repaired by a fact-only arbitration probe.
    if any(
        marker in text
        for marker in (
            "据说", "听说", "有人", "她", "他", "原文", "小说", "台词", "转述",
            "假如", "如果", "要是", "只是举例", "举个例子", "改成", "翻译",
            "喜欢", "爱吃", "偏爱", "讨厌", "不爱", "没说", "并不是", "不是",
        )
    ):
        return True
    verifier = getattr(bank, "verify", None)
    if verifier is None:
        return False
    try:
        frame = verifier.infer(text)
    except (AttributeError, RuntimeError, ValueError, TypeError):
        return True
    if frame is None:
        return False
    act = getattr(frame, "act", "")
    if act in ("block", "check") or bool(getattr(frame, "negative", False)):
        return True
    if act in ("claim", "ask") and not bool(getattr(frame, "reliable", False)):
        return True
    return False


def _event_view(text):
    # Only transparent fillers immediately before a location/companion
    # expression are dropped. Questions, alternatives and negation remain
    # untouched and are rejected by the surrounding arbitration.
    return re.sub(r"还是(?=(?:在|去|到|跟|和|与|同))", "", text)


def _same(a, b):
    fields = ("action", "target", "days_ago", "period", "weather", "words")
    return all(getattr(a, key, None) == getattr(b, key, None) for key in fields)


def inspect(bank, text):
    """Return matching primary and clause records, otherwise None."""
    if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
        return None
    if any(mark in text for mark in ("？", "?", "吗", "是否", "是不是", "要不要")):
        return None
    if _blocked(bank, text):
        return None
    primary = _frame(getattr(bank, "reader", None), text)
    # The clause reader is trained on "在/去/跟..." clauses and can reject a
    # discourse filler immediately before one. Remove only transparent event
    # fillers here; the original utterance still reaches the real write path.
    clause = _frame(getattr(bank, "clause", None), _event_view(text))
    if primary is None or clause is None or not _same(primary, clause):
        return None
    return primary, clause


def propose(
    bank,
    diary,
    text,
    day,
    turn,
    *,
    available=True,
    forget=False,
    background=False,
):
    """Return (state, Recall) only for a verified current event.

    None means the caller should leave its preference route unchanged.
    Questions, explicit negative or uncertain speech, quotes and attribution,
    reader disagreement, partial spans and failed ordinary writes all return
    None. The caller's immutable diary is never modified in place.
    """
    if not available or forget:
        return None
    pair = inspect(bank, text)
    if pair is None:
        return None
    primary, _ = pair
    state, out = context_hear(
        bank,
        diary,
        _event_view(text),
        day,
        turn,
        available=True,
        forget=False,
        background=background,
    )
    if out is None or not isinstance(out, Recall):
        return None
    if out.details.get("event") != "record" or out.sources != (turn,):
        return None
    if not state or not state.rows or state.rows[-1].turn != turn:
        return None
    row = state.rows[-1]
    for field, expected in zip(GROUNDED, primary.words[:3], strict=True):
        cell = row.get(field)
        if cell is None or turn not in cell.witnesses or bank.decode(cell) != expected:
            return None
    return state, out
