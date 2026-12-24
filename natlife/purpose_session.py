"""An action and a reason for asking about it have independent witnesses.

The ledger stores no utterances, and has no route to the arithmetic evaluator.
A candidate is deliberately local to a single turn. It cannot become a
statement of fact by being repeated or rehearsed during an idle cycle.
"""

from dataclasses import replace
from time import monotonic

from .action_follow import Action, Follow, recent
from .occasion_dialogue import Recall
from .purpose_voice import SLOTS
from .timeline import decode, symbols


def witness(c, reading, text):
    """Bind an explicit user reason even when it shares a turn with the task."""
    op = reading.operation
    if not (op["recognized"] and op["committed"] and not op["prior"]):
        return
    s = c.system.purpose.read(text, "task")
    if (
        not s.valid
        or s.score < 0.984
        or s.act not in ("deny", "state", "replace", "suppose", "attribute")
    ):
        return
    op["testimony"] = (s.act, s.motive, s.negative)


def amend(item, act, value, negative, turn):
    if act == "confirm" and (
        item.offered != turn - 1
        or item.origin not in ("guess", "check", "suppose")
        or value != item.candidate
        or value == "none"
    ):
        return item
    before = item
    item = replace(item, updated=turn, candidate="none", offered=0, origin="", prompt=0, proposed=False)
    if act in ("guess", "suppose", "check", "attribute"):
        return replace(
            item, candidate=value, origin=act, offered=turn, prompt=turn, proposed=act == "guess"
        )
    if act in ("deny", "replace", "refute"):
        exclusions = tuple((v, t) for v, t in item.excluded if v != negative) + ((negative, turn),)
        item = replace(item, excluded=exclusions[-4:])
        if item.cause == negative:
            item = replace(item, cause="none", told=0, supporting=())
    if act in ("state", "replace", "confirm"):
        refs = (before.offered, turn) if act == "confirm" else (turn,)
        item = replace(
            item,
            cause=value,
            told=turn,
            supporting=refs,
            excluded=tuple((v, t) for v, t in item.excluded if v != value),
        )
    if act == "withdraw":
        item = replace(item, cause="none", told=0, supporting=())
    if act in ("inquire", "ask", "deny") and not item.told:
        item = replace(item, prompt=turn)
    return item


def observe(prior, c, op, now, style):
    t = c.turn
    if style == "request":
        if op["action"] == "cancel":
            return tuple(i for i in prior if i.kind != "math")
        if not op["recognized"]:
            return prior
        record = c.request_record
        if not op["committed"]:
            # Discussing a prior task can keep it in focus, but cannot make
            # it younger, add testimony or act as evidence of completion.
            if record and op.get("prior") and not op.get("executed"):
                codes = tuple(symbols(record.program.display()))
                return tuple(
                    replace(a, updated=t)
                    if (
                        a.kind == "math"
                        and a.role == record.role
                        and a.turn == record.turn
                        and a.operand == codes
                        and not a.completed
                    )
                    else a
                    for a in prior
                )
            return prior
        if not record or record.turn != t:
            return prior
        codes = tuple(symbols(record.program.display()))
        finished = t if op["executed"] and op["verified"] else 0
        if op["prior"]:
            prev = next(
                (
                    i
                    for i in reversed(prior)
                    if i.kind == "math"
                    and i.operand == codes
                    and i.turn in record.refs
                    and not i.completed
                ),
                None,
            )
            if not prev or not finished:
                return prior
            item = replace(prev, completed=t, updated=t, refs=record.refs, prompt=0, proposed=False)
            return (*[a for a in prior if a is not prev], item)
        item = Action(
            t,
            now,
            "math",
            codes,
            role=record.role,
            refs=record.refs,
            completed=finished,
            decision=record.decision,
            updated=t,
        )
        if op.get("testimony"):
            item = amend(item, *op["testimony"], t)
        return (*prior, item)[-7:]
    target = next((i for i in reversed(prior) if i.turn == op["witness"] and i.kind == op["kind"]), None)
    if target is None:
        return prior
    act = op["update"]
    item = amend(target, act, op["value"], op["negative"], t) if act else replace(target, updated=t)
    return (*[a for a in prior if a is not target], item)


def phase(a, t):
    if not a:
        return "empty"
    if a.told:
        return "affirmed"
    if a.offered:
        return "guess" if a.origin == "guess" else "possible"
    if a.excluded:
        return "excluded"
    return "asking" if a.prompt and t - a.prompt <= 1 else "task"


def profile(a):
    if a.kind != "math":
        return a.kind
    if a.decision in ("decline", "tease"):
        return "chosen"
    if a.decision == "offer":
        return "offered"
    if a.decision and not a.completed:
        return "unresolved"
    return "math"


def topic(a):
    if a.operand:
        return "「" + decode(a.operand) + "」"
    return {"math": "那道算式", "copy": "那次复述", "note": "那件事"}[a.kind]


def interpret(c, text, day, variant, now=None):
    if c.simulation is not None or c.delayed or c.suspended or c.floor_action not in ("pass", "single"):
        return
    now = monotonic() if now is None else now
    reader = getattr(c.system, "moment", None)
    if reader is not None:
        from .moment_session import recall

        remembered = recall(c, reader, c.system.moment_voice, text, day, variant, now)
        if remembered is not None:
            return remembered
    relationships = getattr(c.system, "relationships", None)
    if relationships is not None:
        from .relationship_session import relate

        relation = relate(c, relationships, text, day, variant, now)
        if relation is not None:
            return relation
    trail = recent(c.live_flow, day, c.turn, now)
    acts = [a for a in reversed(trail) if a.role == c.active_role and a.kind in ("copy", "math", "note")]
    a = acts[0] if acts else None
    sense = c.system.purpose.read(text, phase(a, c.turn))
    act = sense.act
    if act == "join" and c.active_role == "none" and getattr(c.system, "invitation", None) is not None:
        # A specific request to take the floor is more informative than
        # the broad proposal to chat. It should receive a listening turn.
        floor, confidence = c.system.invitation.readout(text)
        if floor in ("take", "withhold", "withdraw", "new_topic", "invite") and confidence >= 0.95:
            return
    if getattr(c.system, "joint_voice", None) is not None:
        from .joint_session import communicate

        words = communicate(c, sense, day, variant, now)
        if words is not None:
            return words
    v, n = sense.motive, sense.negative
    voice = c.system.purpose_voice
    turn = c.turn + 1
    conf = sense.score
    # Ask the existing direction reader which event the speaker pointed to.
    # A different recent event is not an acceptable substitute for that one.
    legacy, kind, oldwhy, p, q, r = c.system.action_cue.infer(text, a.state(c.turn) if a else "clear")
    linked = legacy in ("curious", "guess", "known", "self") and min(p, q) > 0.93
    if linked and kind != "recent":
        a = next((item for item in acts if item.kind == kind), None)
    if (
        a
        and not linked
        and act in ("ask", "inquire", "guess")
        and not (a.prompt or a.excluded or a.told or a.offered)
    ):
        invite = getattr(c.system, "invitation", None)
        if invite is not None:
            request, prob = invite.readout(text)
            if request in ("invite", "new_topic") and prob >= 0.95:
                return
    if not sense.valid or act == "other":
        if a and linked and legacy in ("curious", "guess", "known") and a.kind == "math":
            act = {"curious": "ask", "guess": "guess", "known": "recall"}[legacy]
            conf = min(p, q)
        elif a and a.decision and legacy == "self" and linked and not a.completed:
            act = "action"
            conf = min(p, q)
        elif a and legacy == "deny_guess" and p > 0.97 and a.origin == "guess" and a.offered == c.turn:
            act = "refute"
            conf = p
        else:
            return
    refs = []
    value = v
    update = ""
    if act in ("read", "speak"):
        if conf < 0.983 or c.active_role != "none":
            return
        a = None
        angle = act
    elif not a:
        return
    else:
        prompt = a.prompt
        age = c.turn - max(a.turn, a.updated, a.told, a.prompt, a.completed)
        if age > 1 and act not in ("recall", "exclude", "ask", "guess", "action"):
            return
        if age > 1 and not (linked and kind == a.kind):
            return
        refs.extend((*a.refs, a.turn))
        known = "trial" if a.cause == "unspecified" else a.cause
        # Keep the original copy/record expert's ability to ground the
        # literal object, but require agreement for any affirmative update.
        if a.kind in ("copy", "note") and not (a.excluded or a.offered or a.role != "none"):
            if (
                act in ("ask", "recall")
                and linked
                and legacy in ("curious", "known")
                and known in ("none", "precision", "attention", "response", "playful", "trial")
                and (not a.told or a.cause != "trial")
            ):
                return
            if (
                act == "state"
                and legacy == "tell"
                and min(p, q, r) > 0.92
                and oldwhy == v
                and a.prompt
                and c.turn - a.prompt <= 1
            ):
                return Follow(
                    c.system.action_voice.express(v, variant, ""),
                    tuple(dict.fromkeys((a.turn, a.prompt, turn))),
                    "tell",
                    v,
                    a.kind,
                    a.turn,
                    v,
                    min(conf, p, q, r),
                )
        excluded = dict(a.excluded)
        disavowed, negative_turn = a.excluded[-1] if a.excluded else ("none", 0)
        if act in ("state", "replace", "deny"):
            if conf < 0.956:
                return
            if prompt:
                refs.append(prompt)
            if a.told:
                refs.extend(a.supporting or (a.told,))
            if a.offered:
                refs.append(a.offered)
            update = act
            if act == "deny":
                angle = "negative"
                if a.told and known != n:
                    angle, v = "unchanged", known
            else:
                angle = act
        elif act in ("suppose", "attribute", "check"):
            if act == "check" and a.told:
                refs.extend(a.supporting or (a.told,))
                angle = "known" if v == known else "conflict"
                n, v = v, known
            elif act == "check" and v in excluded:
                refs.append(excluded[v])
                angle, n = "exclude", v
            else:
                angle = update = act
        elif act == "confirm":
            if (
                a.offered != c.turn
                or a.origin not in ("guess", "suppose", "check")
                or a.candidate == "none"
                or conf < 0.993
            ):
                return
            angle = update = act
            v = value = a.candidate
            refs.append(a.offered)
        elif act in ("refute", "doubt", "stop_guess"):
            if a.origin not in ("guess", "check", "suppose") or not a.offered:
                return
            if act == "doubt":
                refs.append(a.offered)
                angle = "maybe" if a.origin == "suppose" else "speculation"
                v = a.candidate
            elif act == "stop_guess":
                if not getattr(c.system, "joint_voice", None):
                    return
                op = dict(
                    event="purpose",
                    intent=act,
                    angle="pause_guess",
                    update="pause",
                    value="none",
                    negative="none",
                    why="none",
                    confidence=round(conf, 6),
                    kind=a.kind,
                    witness=a.turn,
                    completed=a.completed,
                    invited=True,
                )
                return Recall(
                    c.system.joint_voice.say("pause_guess", variant),
                    tuple(dict.fromkeys((*refs, a.offered, turn))),
                    op,
                )
            else:
                angle = update = act
                v = n = a.candidate
                refs.append(a.offered)
        elif act == "withdraw":
            if not (a.told or a.offered):
                return
            if a.told:
                refs.extend(a.supporting or (a.told,))
            if a.offered:
                refs.append(a.offered)
            angle = update = act
        elif act == "exclude":
            if not a.excluded:
                angle = "used"
            else:
                angle, n = "exclude", disavowed
                refs.append(negative_turn)
        elif act == "action":
            angle = "done" if a.completed else "pending"
            if a.completed:
                refs.append(a.completed)
        elif act == "inquire":
            if age or not (a.told or a.excluded or a.offered or a.prompt):
                return
            if a.excluded:
                n = disavowed
                refs.append(negative_turn)
            if a.told:
                refs.extend(a.supporting or (a.told,))
            angle = "provoked" if a.told else "open" if a.excluded else "ask"
            update = act if not a.told else ""
        elif act in ("recall", "ask", "guess"):
            if a.told:
                angle, v = "recall", known
                refs.extend(a.supporting or (a.told,))
            elif act == "guess":
                forbidden = set(excluded)
                if a.origin == "guess":
                    forbidden.add(a.candidate)
                v = value = voice.guess(profile(a), variant, forbidden)
                refs.extend(excluded.values())
                if a.origin == "guess":
                    refs.append(a.offered)
                if v == "none":
                    angle = "uncertain"
                else:
                    angle = update = "guess"
            elif act == "ask":
                angle = update = act
            elif a.offered and a.origin in ("suppose", "guess", "check"):
                refs.append(a.offered)
                v = a.candidate
                angle = "maybe" if a.origin == "suppose" else "speculation"
            elif a.excluded:
                refs.append(negative_turn)
                angle, n = "denied", disavowed
            else:
                angle = "uncertain"
        else:
            return
    slots = {"E": topic(a) if a else "", "V": v, "N": n}
    words = voice.render(c.active_role, angle, variant, **{k: slots[k] for k in SLOTS[angle]})
    why = (
        v
        if angle in ("state", "replace", "confirm", "recall", "conflict", "known", "unchanged")
        else "none"
    )
    details = dict(
        event="purpose",
        intent=act,
        angle=angle,
        update=update,
        value=value,
        negative=n,
        why=why,
        confidence=round(conf, 6),
        kind=a.kind if a else "none",
        witness=a.turn if a else 0,
        completed=a.completed if a else 0,
        invited=angle
        in ("ask", "guess", "open", "negative", "provoked", "attribute", "suppose", "check", "conflict"),
    )
    return Recall(words, tuple(dict.fromkeys([i for i in refs if 0 < i < turn] + [turn])), details)
