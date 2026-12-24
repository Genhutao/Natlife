"""Bounded action memory for a pending or resolved explanation.

A witness points to a proposal or delivery. Only a nonzero completion on an
identified request is evidence of its result. A question about the
sender's intentions is not evidence of an intention. Only a later user report
can supply an attributed cause. Guesses and free associations cannot supply it.
"""

from dataclasses import dataclass, replace
from time import monotonic

from .dialogue_state import MAX_NAME
from .timeline import decode, symbols


@dataclass(frozen=True)
class Action:
    turn: int
    at: float
    kind: str
    operand: tuple = ()
    cause: str = "none"
    told: int = 0
    prompt: int = 0
    proposed: bool = False
    role: str = "none"
    decision: str = ""
    refs: tuple = ()
    completed: int = 0
    excluded: tuple = ()
    candidate: str = "none"
    origin: str = ""
    offered: int = 0
    supporting: tuple = ()
    updated: int = 0

    def state(self, turn):
        if self.prompt and 0 <= turn - self.prompt <= 1:
            return "offered" if self.proposed else "asking"
        if self.told:
            return "told"
        return "observed"


def recent(flow, day, turn, now):
    if not flow or flow.context.day != day or flow.context.turn != turn:
        return ()
    return tuple(a for a in flow.actions if 0 <= turn - a.turn < 9 and 0 <= now - a.at <= 720)


def short(text):
    codes = tuple(symbols(text))
    return codes if len(codes) <= MAX_NAME else ()


def observe_action(flow, day, c, out, now):
    tick = bool(out.get("tick"))
    turn = c.turn
    prior = recent(flow, day, turn if tick else turn - 1, now)
    prior = tuple(a for a in prior if a.role == c.active_role)
    if out.get("corrected"):
        return ()
    op = out.get("operation") or {}
    style = out.get("style")
    if (
        not tick
        and style in ("purpose", "request")
        and getattr(getattr(c, "system", None), "purpose", None) is not None
    ):
        from .purpose_session import observe

        return observe(prior, c, op, now, style)
    if (
        not tick
        and style == "conversation"
        and op.get("discussed")
        and op.get("anchor")
        in (
            "obliged",
            "discretion",
            "prior_done",
            "prior_request",
            "inverse_request",
            "initial_done",
            "initial_request",
            "request_owner",
            "prior_formula",
            "moment",
        )
    ):
        # Carry focus, without creating a new request, answer, or motive.
        return tuple(
            replace(a, updated=turn) if a.turn == op["discussed"] and a.kind in ("math", "copy") else a
            for a in prior
        )
    if (
        not tick
        and style == "conversation"
        and op.get("anchor") == "moment"
        and op.get("field") in ("formula", "value")
        and not op.get("discussed")
    ):
        # A failed lookup is not a topic switch or positive confirmation.
        # Keep the matching proposal without renewing or authorizing it.
        return tuple(a for a in prior if a.kind == "math") if c.active_role != "none" else prior
    if c.active_role != "none":
        return prior if tick else ()
    if not out.get("text"):
        return prior
    if tick:
        if out.get("voluntary"):
            # A volunteered contribution has no new user-turn number. It can
            # explain our own speech but is never attributed to the user.
            return (*[a for a in prior if a.kind != "initiative"], Action(turn, now, "initiative"))[-7:]
        return prior
    if style == "action_follow":
        act = op["intent"]
        if act in ("meow", "bark", "play", "laugh"):
            return prior
        target = next(
            (a for a in reversed(prior) if a.turn == op["witness"] and a.kind == op["kind"]), None
        )
        if target is None:
            return prior
        item = replace(target, prompt=0, proposed=False)
        if act == "tell":
            item = replace(
                item,
                cause=op["why"],
                told=turn,
                updated=turn,
                supporting=(turn,),
                candidate="none",
                origin="",
                offered=0,
            )
        elif act == "retract":
            item = replace(
                item,
                cause="none",
                told=0,
                updated=turn,
                supporting=(),
                candidate="none",
                origin="",
                offered=0,
            )
        elif act in ("curious", "guess", "known", "deny_guess") and not item.told:
            item = replace(item, prompt=turn, proposed=act == "guess")
        return (*(a for a in prior if a is not target), item)
    if style == "verbatim" and op.get("operation") in (
        "span",
        "echo",
        "last_reply",
        "last_user",
        "target",
    ):
        item = Action(turn, now, "copy", short(out["text"]))
    elif style == "quantity" or (style == "request" and op.get("executed") and op.get("verified")):
        item = Action(turn, now, "math")
    elif style == "occasion" and op.get("event") in ("append", "amend", "record"):
        item = Action(turn, now, "note")
    else:
        # An unrelated exchange closes the invitation to give a reason.
        return tuple(replace(a, prompt=0, proposed=False) if a.prompt else a for a in prior)
    return (*prior, item)[-7:]


@dataclass(frozen=True)
class Follow:
    text: str
    sources: tuple
    intent: str
    angle: str
    kind: str
    witness: int
    why: str
    confidence: float

    def report(self):
        return dict(
            event="action_follow",
            intent=self.intent,
            kind=self.kind,
            witness=self.witness,
            angle=self.angle,
            why=self.why,
            confidence=round(self.confidence, 6),
        )


def follow(c, text, day, flow, variant, now=None):
    if (
        c.simulation is not None
        or c.delayed
        or c.floor_action not in ("pass", "single")
        or c.active_role != "none"
    ):
        return None
    trail = recent(flow, day, c.turn, monotonic() if now is None else now)
    human = next((a for a in reversed(trail) if a.kind != "initiative"), None)
    state = human.state(c.turn) if human else "clear"
    act, kind, why, p, q, r = c.system.action_cue.infer(text, state)
    if act == "other" or p < 0.90:
        return None
    this = c.turn + 1
    target = human if kind == "recent" else next((a for a in reversed(trail) if a.kind == kind), None)
    tag = target.kind if target else kind
    witness = target.turn if target else 0
    refs = []
    topic = ""
    known = "none"
    if act in ("meow", "bark", "play", "laugh"):
        if p < 0.966:
            return None
        angle = act
        if act == "play":
            topic = decode(short(text))
        if act == "meow" and human and state in ("asking", "offered"):
            refs = [human.turn, human.prompt]
            angle = "meow_pending"
        else:
            tag = "recent"
            witness = 0
    elif q < 0.78 or (kind == "initiative" and act != "self"):
        return None
    elif not target:
        if act in ("tell", "release", "deny_guess", "retract", "again"):
            return None
        if kind == "recent":
            if act != "curious":
                return None
            angle = "curious"
        else:
            angle = "missing"
    else:
        refs = [target.turn]
        if act == "again":
            if tag != "copy" or not target.operand:
                return None
            return Follow(
                decode(target.operand), (*refs, this), act, "again", tag, witness, "none", min(p, q)
            )
        if act == "self":
            if target.decision and not target.completed:
                return None
            if target.completed:
                refs.append(target.completed)
            angle = "self_" + tag
        elif act in ("known", "curious", "guess") and target.told:
            from .action_voice import ANGLES

            known = target.cause
            angle = "recall_" + known
            if angle not in ANGLES:
                return None
            refs.extend((*target.supporting, target.told))
        elif act == "curious":
            angle = tag if kind != "recent" or target.turn == c.turn else "curious"
        elif act == "known":
            angle = "unknown"
        elif act == "guess":
            angle = "guess_copy" if tag == "copy" else "guess"
        elif act == "tell":
            if getattr(c.system, "purpose", None) is not None:
                # Do not convert a rejected attribution into an affirmative
                # statement via another reader's narrower training alphabet.
                return None
            if (
                r < 0.9
                or why == "none"
                or target is not human
                or state not in ("asking", "offered", "told")
            ):
                return None
            # Do not turn an unrelated out-of-context sentence into an update.
            if state == "told" and c.turn != human.told:
                return None
            known = angle = why
            refs.append(human.prompt or human.told)
            p = min(p, r)
        elif act == "release":
            angle = act
        elif act == "retract" and target.told:
            angle = act
            refs.append(target.told)
        elif act == "deny_guess" and state == "offered" and target is human:
            angle = act
            refs.append(target.prompt)
        else:
            return None
        if angle in ("copy", "self_copy", "guess_copy"):
            topic = decode(target.operand)
    words = c.system.action_voice.express(angle, variant, topic)
    if not words or (topic and topic not in words):
        return None
    return Follow(words, tuple(dict.fromkeys((*refs, this))), act, angle, tag, witness, known, min(p, q))
