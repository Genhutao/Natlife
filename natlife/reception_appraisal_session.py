"""Short feedback addressed to the speaker. Recollection must not extend its lifetime."""

from .joint_session import available
from .reception_appraisal import ITEMS
from .role_goal_plan import VARIANTS
from .word_use_session import Proposal


def prior(c, day, now):
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    for row in reversed(rows):
        k = getattr(row, "appraisal", "")
        if not k or k == "read":
            continue
        if k not in ITEMS[1:] or row.revoked or c.turn - row.turn >= 7 or now - row.created >= 165:
            break
        referenced = (
            rows[-1].turn == c.turn == row.turn + 1
            and rows[-1].appraisal == "read"
            and row.turn in rows[-1].witnesses
        )
        immediate = (
            (c.turn == row.turn or referenced) and now - row.created < 90 and not c.live_flow.sends
        )
        return row.turn, (k, "present" if immediate else "faded")
    return 0, ("none", "absent")


def propose(c, text, day, variant, now):
    net = c.system.appraisal
    source, context = prior(c, day, now)
    response = net.read(c.system.reception, text, context)
    if not response:
        return
    actor = getattr(c.system, "role_entry", None)
    if actor and actor.perceive(text).kind in ("cat", "knight", "villain", "exit", "describe"):
        return
    act = response.act
    role = c.active_role
    refs = [c._origin("actor")] if role != "none" else []
    if response.move == "recall":
        if (act == "unknown") != bool(not source):
            return
        if source and act != "recall_" + context[0]:
            return
        refs.append(source)
    elif response.move == "withdraw" or act == "shy":
        if not source or context[1] != "present":
            return
        refs.append(source)
        if response.move == "withdraw" and source != c.turn:
            refs.append(c.turn)
    style = "cat" if role == "cat" else "plain"
    line = net.voice.spell((act, style, VARIANTS[variant % len(VARIANTS)]))
    if not line:
        return
    op = dict(
        event="word_use",
        intent="appraisal",
        move=response.move,
        angle=act,
        stance=response.valence,
        confidence=round(response.confidence, 6),
    )
    if role == "cat" and response.move in ITEMS[1:] and getattr(c.system, "acting", None):
        from .word_acting import attend, features

        rows = available(c.live_flow, day, c.turn, c.active_role, now)
        turn = c.turn + 1
        cue = "gentle" if response.valence == "warm" else "repair"
        trace = c.system.acting.policy.choose(features(cue, attend(rows, now, turn), now, turn))
        op.update(affect_state=list(trace.state), motion=trace.motion)
    return Proposal(line, tuple(dict.fromkeys(t for t in (*refs, c.turn + 1) if t)), op)


def describe(op, checks):
    if op["move"] == "recall":
        if op["angle"] == "unknown":
            return "近期没有找到能确认的那句评价。"
        checks.append("回查先前的评价，不把这次提问记成新的夸奖。")
        return "你想知道刚才是怎么评价我的。"
    if op["angle"] == "shy":
        checks.append("你刚才也夸过我。")
    return dict(
        cute="你在夸我可爱。",
        ability="你肯定了我的表现。",
        caring="你在说我让你感到被照顾。",
        jab="你可能在说我犯傻了，也可能是在逗我。",
        withdraw="你在纠正我，我刚才把那句话当成了夸奖。",
        name_dispute="你在澄清刚才的话和取名无关。",
        unspecified="你提醒我别替你决定要不要听建议。",
    )[op["move"]]
