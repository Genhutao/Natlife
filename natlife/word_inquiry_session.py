"""Retrieve only the selected local channel. Never assert a scene transition from a question."""

from .joint_session import available
from .role_goal_plan import VARIANTS
from .verbatim import Tape
from .word_sharing import SLOT
from .word_use_session import Proposal


def channels(c, day, now):
    tape = (c.tape or Tape()).retain(day, c.turn + 1)
    flow = c.live_flow
    current = flow and flow.context.day == day and flow.context.turn == c.turn
    user, reply = tape.request, tape.answer
    if not current:
        return (), (), False
    if not 0 <= now - flow.heard < 180:
        user = ()
    spontaneous = bool(flow.sends)
    if spontaneous:
        reply = flow.last_send
    if not 0 <= now - flow.said < 180:
        reply = ()
    return user, reply, spontaneous


def propose(c, text, day, variant, now):
    net = c.system.inquiry
    x, y, extra = channels(c, day, now)
    access = tuple("present" if row else "missing" for row in (x, y))
    # The address student improved reported-speech contrast but regressed on
    # unknown nouns. Use each student's own calibrated field for its task.
    base = c.system.sharing.reader.primary
    address = net.addresses.read(base, text, access)
    if address and address.topic == "speech":
        cue = address
    else:
        cue = net.read(base, text, access)
        if cue and cue.topic != "food":
            return
    if not cue:
        return
    refs = []
    part = ""
    source = 0
    recent = False
    if cue.topic == "speech" and cue.relation == "content" and cue.actor in ("host", "guest"):
        if cue.reference != "none":
            return
        codes = y if cue.actor == "host" else x
        if not codes:
            if cue.effect != "uncertain":
                return
        else:
            if cue.effect != "said_" + cue.actor:
                return
            part = "".join(map(chr, codes))
            source = c.turn
            if cue.actor == "host":
                recent = extra
                if extra:
                    refs.extend(c.live_flow.send_refs)
                else:
                    rows = available(c.live_flow, day, c.turn, c.active_role, now)
                    if rows and rows[-1].turn == c.turn:
                        refs.extend(rows[-1].witnesses)
            refs.append(source)
    elif cue.topic == "food" and cue.relation == "permission":
        if cue.reference != "item" or cue.effect != "for_" + cue.actor:
            return
        part = text[cue.start : cue.end]
        if not part.isalnum():
            return
        if c.active_role == "cat":
            refs.append(c._origin("actor"))
    else:
        return
    style = "cat" if c.active_role == "cat" else "plain"
    line = net.voice.spell((cue.effect, style, VARIANTS[variant % len(VARIANTS)]))
    if not line or line.count(SLOT) != int(bool(part)):
        return
    op = dict(
        event="word_use",
        intent="inquiry",
        move=cue.topic,
        angle=cue.effect,
        owner=cue.actor,
        reference=cue.reference,
        origin=source,
        voluntary_source=recent,
        confidence=round(cue.confidence, 6),
    )
    return Proposal(
        line.replace(SLOT, part), tuple(dict.fromkeys(k for k in (*refs, c.turn + 1) if k)), op
    )


def describe(op, checks):
    if op["move"] == "food":
        checks.append("询问能不能吃，尚未确认有人分过或吃过。")
        return {
            "guest": "你在问自己能不能吃。",
            "host": "你在问我能不能吃。",
            "animal": "你在问小动物能不能吃。",
        }[op["owner"]]
    if not op["origin"]:
        return "没有找到可以确认的上一句原话。"
    checks.append("只核对上一轮的原话，不据此增加一条经历。")
    if op["voluntary_source"]:
        return "你问的是我刚才主动补的那句话。"
    return "你想核对我刚才的回复。" if op["owner"] == "host" else "你想核对你刚刚发的原话。"
