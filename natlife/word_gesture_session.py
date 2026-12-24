"""Track direction, accepted scene actions and the user's immediate objection.

The lookup works on typed, time-limited events only. The question does
not count as another event, and no character can take an action from an
old role. A replayed sentence has no effect on the scene.
"""

from dataclasses import dataclass

from .role_goal_plan import VARIANTS
from .word_acting import attend, features
from .word_gesture import SPEECH
from .word_use_session import Proposal


@dataclass(frozen=True)
class Interaction:
    kind: str
    speaker: str
    act: str
    origin: int


def observed(op):
    if op.get("intent") != "gesture":
        return
    return Interaction(op["contact"], op["initiator"], op["move"], op["origin"])


def recent(rows, turn, now):
    return tuple(
        r
        for r in rows
        if r.interaction
        and r.interaction.act in ("act", "same", "reverse")
        and not r.revoked
        and 0 < turn - r.turn <= 9
        and 0 <= now - r.created < 230
    )


def active(rows, turn, now, sends):
    if sends or not rows or rows[-1].turn != turn - 1:
        return
    last = rows[-1]
    if not last.interaction or last.revoked:
        return
    if last.interaction.act == "recall":
        # An explicit memory can span a pause. It cannot undo one.
        if last.interaction.origin != last.turn - 1:
            return
        last = next((r for r in reversed(rows[:-1]) if r.turn == last.interaction.origin), None)
    if last is None or not last.interaction or last.interaction.act not in ("act", "same", "reverse"):
        return
    root = next((r for r in rows if r.turn == last.interaction.origin), None)
    if (
        root
        and root.interaction
        and not root.revoked
        and not last.revoked
        and 0 < turn - root.turn <= 5
        and 0 <= now - root.created < 150
    ):
        return last


def propose(c, text, rows, variant, now):
    if c.active_role != "cat":
        return
    turn = c.turn + 1
    prev = active(rows, turn, now, getattr(c.live_flow, "sends", 0))
    kind, who = (prev.interaction.kind, prev.interaction.speaker) if prev else ("none", "none")
    g = c.system.gesture
    cue = g.net.link(text, (kind, who, "cat"))
    if not cue:
        return
    owner, action, topic = cue.speaker, cue.act, cue.kind
    actor = c._origin("actor")
    refs = [actor]
    origin = turn
    state = None
    reply = ""
    if action == "stop":
        reply = "stop"
        if prev:
            refs.append(prev.turn)
    elif action == "listen":
        reply = "listen"
    elif action in ("recall", "refocus"):
        prior = next(
            (
                r
                for r in reversed(recent(rows, turn, now))
                if topic == "none" or r.interaction.kind == topic
            ),
            None,
        )
        if prior:
            origin = prior.turn
            refs.append(origin)
            topic, owner = prior.interaction.kind, prior.interaction.speaker
            reply = f"recall_{topic}_{owner}"
        else:
            origin = 0
            reply = "unknown"
    elif action in ("act", "reverse", "same"):
        if action != "act":
            if not prev or prev.interaction.kind != topic or (action == "same") != (who == owner):
                return
            origin = prev.interaction.origin
            refs.extend([origin, prev.turn])
            if rows[-1].turn != prev.turn:
                refs.append(rows[-1].turn)
        reply = f"do_{topic}_{owner}"
        frame = features("lively" if topic == "toy" else "gentle", attend(rows, now, turn), now, turn)
        state = c.system.acting.policy.choose(frame).state
    if reply not in getattr(g.voice, "schema", SPEECH)[0]:
        return
    line = g.voice.spell((reply, VARIANTS[variant % len(VARIANTS)]))
    if not line:
        return
    op = dict(
        event="word_use",
        intent="gesture",
        contact=topic,
        initiator=owner,
        move=action,
        origin=origin,
        performed=False,
        scene_only=True,
        confidence=round(cue.confidence, 6),
    )
    # Labels describe the current utterance only. They are not used as another
    # row of memory and never replayed as fresh requests.
    focus = getattr(cue, "focus", ())
    if focus:
        kept = [i for i, y in enumerate(focus) if y == 1]
        if kept and kept == list(range(kept[0], kept[-1] + 1)):
            op["retained_span"] = [kept[0], kept[-1] + 1]
    if state:
        op.update(affect_state=list(state), motion=topic)
    return Proposal(line, tuple(dict.fromkeys(x for x in (*refs, turn) if x)), op)


def describe(op, checks):
    if op["move"] == "stop":
        return "这次互动到这里停下。"
    if op["move"] == "listen":
        return "你希望我先安静陪着，听你说完。"
    if op["move"] in ("recall", "refocus"):
        if not op["origin"]:
            return "近期没有找到这个场景动作的依据。"
        checks.append("只回查已经回应的互动，不重做动作。")
    elif op["move"] in ("same", "reverse"):
        checks.append("沿用之前的动作种类，按当前要求确认由谁主动。")
    return "小猫是这次互动的发起方。" if op["initiator"] == "actor" else "这次是你主动和小猫互动。"
