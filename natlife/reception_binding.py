"""Bind who asked for advice to short-lived positions, separately from mood.

Only a delivered, accepted act constitutes a write. A quote about somebody
else and a past event never silently change how the user wants us to respond.
"""

from dataclasses import dataclass, replace

import torch

from .affective_memory import MODES, SLOTS, N
from .affective_temporal import Trace
from .reception_source import NEED, Interest
from .role_goal_plan import VARIANTS
from .word_use_session import Proposal


@dataclass(frozen=True)
class Support:
    key: bytes | None  # None for the user, anonymous peers have a separate position
    value: int
    turn: int
    created: float
    past: bool = False


def relevant(f, c, day, now, turn):
    if not f or f.context.day != day or f.context.turn != turn or f.context.role != c.active_role:
        return ()
    return tuple(r for r in f.support if 0 <= turn - r.turn < 10 and 0 <= now - r.created < 230)


def mode(c, day, preference):
    # A dual statement gets one dedicated reply. Preserve the two emotion
    # vectors exactly, including when the speakers disagree on what to do.
    state = c.affect_trace
    if state is None or state.day != day:
        rows = torch.zeros(1, SLOTS)
        rows[:, [0, N]] = 1
        state = Trace(rows, ((), (), ()), (0, 0, 0), day, c.turn)
    rows = state.rows.clone()
    rows[:, 2 * N :] = 0
    rows[:, 2 * N + MODES.index("listen" if preference == "listen" else "open")] = 1
    keep = preference == "listen"
    c.affect_trace = replace(
        state,
        rows=rows,
        day=day,
        turn=c.turn,
        stamped=(*state.stamped[:2], c.turn if keep else 0),
        citations=(*state.citations[:2], (c.turn,) if keep else ()),
    )


def observe(f, c, day, out, now):
    rows = relevant(f, c, day, now, c.turn - 1)
    if out.get("corrected"):
        return ()
    if not out.get("outgoing") or not out.get("text") or not out.get("ended"):
        return rows
    witness = getattr(c, "witness", None)
    op = out.get("operation") or {}
    if op.get("intent") == "appraisal" and op.get("move") == "unspecified":
        mode(c, day, "open")
        return tuple(r for r in rows if r.key is not None or r.past)
    if isinstance(witness, Interest) and (out.get("operation") or {}).get("intent") == "support":
        if witness.event in ("read", "earlier"):
            return rows
        if witness.user != "unknown":
            rows += (Support(None, NEED.index(witness.user), c.turn, now, witness.event == "past"),)
            if witness.event == "tell":
                mode(c, day, witness.user)
        if witness.peer != "unknown":
            if witness.owner is None:
                # An uncertain name cannot be attached to any known peer,
                # nor may a subsequent pronoun accidentally revive one.
                rows = tuple(r for r in rows if r.key is None)
            else:
                rows += (Support(witness.owner, NEED.index(witness.peer), c.turn, now),)
    else:
        a = out.get("affective") or {}
        req = a.get("request")
        if a.get("active") and req in NEED[1:] and a.get("action") == req:
            rows += (Support(None, NEED.index(req), c.turn, now),)
    return rows[-18:]


def lookup(rows, key, earlier):
    if key == b"":
        peers = {r.key for r in rows if r.key is not None}
        if len(peers) != 1:
            return
        key = next(iter(peers))
    found = [r for r in rows if r.key == key and (earlier or not r.past)]
    if found:
        if earlier:
            return next((r for r in reversed(found) if r.past), found[0])
        return found[-1]


def bind(c, signal, day, variant, now):
    event, scope = signal.event, signal.act
    if event == "tell" and scope == "user":
        return
    if (event, scope) not in (("report", "peer"), ("tell", "both"), ("past", "user")) and event not in (
        "read",
        "earlier",
    ):
        return
    style = "cat" if c.active_role == "cat" else "plain"
    refs = [c._origin("actor")] if style == "cat" else []
    a, b = signal.user, signal.peer
    if event in ("read", "earlier"):
        rows = relevant(c.live_flow, c, day, now, c.turn)
        if scope != "peer":
            user = lookup(rows, None, event == "earlier")
            if user:
                refs.append(user.turn)
                a = NEED[user.value]
        if scope != "user" and signal.owner is not None:
            peer = lookup(rows, signal.owner, event == "earlier")
            if peer:
                refs.append(peer.turn)
                b = NEED[peer.value]
    line = c.system.reception.account.spell(
        (event, scope, a, b, style, VARIANTS[variant % len(VARIANTS)])
    )
    if not line:
        return
    refs = tuple(dict.fromkeys(x for x in (*refs, c.turn + 1) if x))
    return Proposal(
        line,
        refs,
        dict(
            event="word_use",
            intent="support",
            move=event,
            angle=scope,
            user_need=a,
            peer_need=b,
            confidence=round(signal.confidence, 6),
        ),
        witness=signal,
    )


def describe(op, checks):
    if op["move"] == "report":
        return "你转述了对方对陪伴的期待，我把它和你的需要分开记录。"
    if op["move"] == "past":
        return "你说的是过去的需要，现在的想法还要另外确认。"
    if op["move"] == "tell":
        return "你提到了两个人各自想得到的回应。"
    checks.append("只引用当时明确表达过的需要，提问不会把旧记录变成新要求。")
    return (
        "你问的是之前想得到的回应。" if op["move"] == "earlier" else "你想核对当时说过需要怎样的陪伴。"
    )
