"""Receive feedback on an actual reply without treating it as new testimony."""

from dataclasses import dataclass

from .joint_session import available
from .reception_source import Interest
from .role_goal_plan import VARIANTS
from .word_adjustment import FORMS
from .word_adjustment_session import focus, nearby
from .word_use_session import Proposal


@dataclass(frozen=True)
class Evidence:
    cue: str
    source: int = 0
    code: str = ""
    turn: int = 0


def marker(out):
    """Distinguish a presented assertion, a latent draft, and a pending task."""
    if out.get("floor") == "quiet" and not out.get("text"):
        return "held"
    if not out.get("outgoing") or not out.get("text"):
        return "empty"
    if out.get("style") in (
        "purpose",
        "request",
        "action_follow",
        "verbatim",
        "interaction",
        "quantity",
        "invitation",
        "occasion",
        "role_exit",
        "theatre",
    ):
        return "busy"
    return "statement"


def attend(c, day, now):
    f = c.live_flow
    if (
        not f
        or f.context.day != day
        or f.context.turn != c.turn
        or f.sends
        or f.context.role != c.active_role
        or not 0 <= now - f.heard < 160
    ):
        return Evidence("empty")
    delivered = getattr(f.context, "delivery", "empty")
    if delivered in ("busy", "empty"):
        return Evidence(delivered)
    held = delivered == "held"
    turn = c.turn - int(held)
    rows = available(f, day, c.turn, c.active_role, now)
    item = next((row for row in reversed(rows) if row.turn == turn), None)
    s = getattr(item, "regulation", None)
    if s and not s.closed and not item.revoked:
        axis = FORMS[s.code][0]
        prior = focus(nearby(rows, c.turn, now), axis)
        if prior and prior.code == s.code and prior.source == s.source:
            return Evidence(("held_" if held else "") + axis, s.source, s.code, turn)
    if held or not c.turn:
        return Evidence("empty")
    return Evidence("statement", c.turn, "", c.turn)


def propose(c, text, day, variant, now, *, holding=False):
    # The same learned reader also updates listening preferences through
    # AffectiveMemory.step. Those requests must reach its recurrent state.
    listener = c.system.reception
    e = attend(c, day, now)
    if holding and not e.cue.startswith("held_"):
        return
    reading = listener.decide(text, e.cue)
    if isinstance(reading, Interest):
        if not holding:
            from .reception_binding import bind

            return bind(c, reading, day, variant, now)
        return
    if reading is None or reading.act in ("pass", "listen", "advice"):
        return
    if reading.event == "return" and getattr(listener, "previous", None) is not None:
        # An elliptical question must agree with the previous listener
        # before inheriting an unrelated property from a preceding turn.
        prior = listener.previous.decide(text, e.cue)
        if prior is None or prior.act != reading.act:
            return
    kind = reading.act
    release = kind in ("resume_speed", "resume_detail")
    if release != holding:
        return
    key = "cat" if c.active_role == "cat" else "plain"
    style = VARIANTS[variant % len(VARIANTS)]
    closed = ""
    current = c.turn + 1
    references = []
    if key == "cat":
        references.append(c._origin("actor"))
    if kind in ("end_speed", "end_detail"):
        closed = kind.split("_")[1]
        if e.cue == closed:
            references.extend((e.source, e.turn))
    else:
        if not e.source or not e.turn or e.cue in ("empty", "busy"):
            return
        if kind not in ("accept", "repair") and kind.split("_")[-1] != e.cue.split("_")[-1]:
            return
        if kind == "repair" and e.cue in ("speed", "detail"):
            closed = e.cue
        references.extend((e.source, e.turn))
        if release:
            references.append(c.turn)
    if kind in ("recall_speed", "recall_detail"):
        if not e.code:
            return
        line = c.system.adjustment.recall.spell((*FORMS[e.code], key, style))
    else:
        line = listener.speaker.spell((kind, key, style))
    if not line:
        return
    refs = tuple(dict.fromkeys(t for t in (*references, current) if t))
    return Proposal(
        line,
        refs,
        dict(
            event="word_use",
            intent="receipt",
            move=reading.event,
            angle=kind,
            release=release,
            closed=closed,
            context=e.cue,
            confidence=round(reading.confidence, 6),
        ),
    )


def describe(op, checks):
    action = op["angle"]
    if op.get("closed"):
        checks.append("暂停沿用这一项短时反馈，其他话题仍按原来的记录处理。")
    if op.get("release"):
        return "你已经说完了，我可以接着刚才的话题说。"
    if action == "accept":
        return "你在认同我刚才的说法。"
    if action == "repair":
        return "你不同意刚才的理解，需要再确认。"
    if action.startswith("end_"):
        return "你想先放下这个话题。"
    if action.startswith("recall_"):
        return "我在回看你刚才希望我怎样回答。"
    return "你沿用刚才的话题，把问题转向了我。"
