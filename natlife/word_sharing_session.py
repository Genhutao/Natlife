"""Shared scene state. Only an accepted utterance or a delivered preference can write.

A learned head marks the span. The item and the status have independent
citations; a read is never a fresh item. This is local role play, never an
observation of a physical transfer or a fact for the user's diary.
"""

from .joint_session import available
from .role_goal_plan import VARIANTS
from .word_sharing import SLOT
from .word_sharing_binding import Portion
from .word_use_session import Proposal


def offered(c, out, now):
    if not out.get("outgoing") or not out.get("text") or not out.get("ended") or out.get("corrected"):
        return
    actor = getattr(c.system, "role_entry", None)
    if hasattr(actor, "scene_portion"):
        staged = actor.scene_portion(c, out, now)
        if staged is not None:
            return staged
    op = out.get("operation") or {}
    if out.get("style") == "word_use" and op.get("intent") == "sharing":
        saved = getattr(c, "witness", None)
        return saved if isinstance(saved, Portion) else None
    if out.get("style") != "food" and not (
        out.get("style") == "social_subject"
        and (out.get("speaker_view") or {}).get("expression") == "preference"
    ):
        return
    t = out["text"]
    mark = c.system.sharing.reader.read(t, ("delivered", "empty", "none"))
    if mark and mark.act == "mention" and mark.source == "span" and mark.phase == "mentioned":
        return Portion.write(
            c.system,
            t[mark.start : mark.end],
            c.turn,
            now,
            mark.phase,
            (c._origin("actor") or 0) if c.active_role != "none" else 0,
        )


def locate(c, day, now, actor):
    f = c.live_flow
    rows = available(f, day, c.turn, c.active_role, now)
    last = next((r for r in reversed(rows) if r.portion), None)
    if last and not last.revoked:
        v = last.portion
        if v.actor == actor and v.strength(c.turn, now) >= 0.13:
            prior_query = (
                rows[-1].turn == c.turn == last.turn + 1
                and (
                    (rows[-1].topic == "meal" and rows[-1].origin == v.origin)
                    or (rows[-1].meaning == "last_answer" and rows[-1].origin == last.turn)
                )
                and last.turn in rows[-1].witnesses
            )
            focus = (last.turn == c.turn or prior_query) and not f.sends
            return last, ("incoming", v.phase, "focus" if focus else "dormant")
    return None, ("incoming", "empty", "none")


def propose(c, text, day, variant, now):
    net = c.system.sharing
    current = c.turn + 1
    actor = (c._origin("actor") or 0) if c.active_role != "none" else 0
    last, state = locate(c, day, now, actor)
    cue = net.reader.read(text, state)
    if not cue or cue.effect in ("pass", "notice") or cue.act == "mention":
        return
    if (cue.source == "unknown") != (cue.phase == "empty"):
        return
    refs = [actor]
    item = ""
    origin = 0
    since = now
    witness = None
    if cue.source == "prior":
        if not last:
            return
        prior = last.portion
        if state[2] == "dormant" and cue.act in ("receive", "decline", "lack"):
            return
        origin, since = prior.origin, prior.since
        refs.extend((origin, last.turn))
        item = prior.recall(c.system, c.turn, now)
        if not item:
            return
    elif cue.source == "span":
        item = text[cue.start : cue.end]
        origin = current
    elif cue.source != "unknown" or cue.act not in ("ask", "give", "protest"):
        return
    if item and (not item.isalnum() or len(item) > 14):
        return
    if item and cue.act not in ("name", "history"):
        witness = (
            prior.move(c.system, cue.phase)
            if cue.source == "prior"
            else Portion.write(c.system, item, origin, since, cue.phase, actor)
        )
        if witness is None:
            return
    style = "plain" if c.active_role == "none" else "cat" if c.active_role == "cat" else "story"
    line = net.voice.spell((cue.effect, style, VARIANTS[variant % len(VARIANTS)]))
    if not line or line.count(SLOT) != int(bool(item)):
        return
    op = dict(
        event="word_use",
        intent="sharing",
        move=cue.act,
        angle=cue.effect,
        owner=cue.party,
        reference=cue.source,
        origin=origin,
        prior=state[1],
        phase=cue.phase,
        tone=cue.affect,
        performed=False,
        scene_only=True,
        confidence=round(cue.confidence, 6),
    )
    return Proposal(
        line.replace(SLOT, item),
        tuple(dict.fromkeys(t for t in (*refs, current) if t)),
        op,
        witness=witness,
    )


def describe(op, checks):
    if op["reference"] == "unknown":
        return "还没确定你说的是哪样吃的。"
    if op["reference"] == "prior":
        checks.append("沿用这个场景中之前提到的食物，单独核对递出和收到。")
    if op["tone"] == "upset":
        checks.append("这句听起来有点委屈，先回应你没拿到的感受。")
    return dict(
        ask="你也想尝一份。",
        protest="你在问为什么没分给你吃。",
        lack="你说自己还没拿到。",
        receive="这次你说已经接到了。",
        decline="你现在不想要这份吃的。",
        give="这次是你主动分给我。",
        name="你想回忆刚才说的是哪样吃的。",
        history="我在核对是谁给谁，以及有没有确认收到。",
    )[op["move"]]
