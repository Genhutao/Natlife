"""Use the previous accepted relation as a small, typed focus in the shared conversation."""

from .joint_session import available
from .occasion_dialogue import Recall
from .relationship import EMPTY


def testimony(rows, turn, now):
    """Collect the newest uncorrected run of a first-person attribution.

    A repeated question never renews the underlying evidence. A third party
    can have the very same feeling without corroborating a user statement.
    """
    seen = []
    for row in reversed(rows):
        if turn - row.turn > 6 or now - row.created >= 240:
            continue
        if row.revoked:
            break
        rel = row.relation
        if len(rel) != 4 or rel[:2] != ("user", "user") or rel[-1] != "said":
            continue
        if seen and seen[-1].relation[2] != rel[2]:
            break
        seen.append(row)
    return tuple(reversed(seen))


def relate(c, model, text, day, variant, now, *, without=""):
    rows = available(c.live_flow, day, c.turn, c.active_role, now)
    last = rows[-1] if rows else None
    previous = EMPTY
    if (
        last
        and last.turn == c.turn
        and last.relation
        and without != "focus"
        and not getattr(c.live_flow, "sends", 0)
        and now - last.created < 240
    ):
        previous = last.relation
    reading = model.understand(text, previous)
    if reading is None or reading.confidence < 0.94 or (reading.link and previous == EMPTY):
        return
    # Explicit self-reference can cue a still-live personal attribution
    # across a diversion. Have the same neural binder re-read with that
    # evidence. Bare deixis must stay locked to the adjacent turn.
    supporting = ()
    if (
        len(model.focus) == 4
        and without != "focus"
        and reading.angle
        in (
            "user_regard",
            "user_known_hurt",
            "user_known_kind",
            "remember_hurt",
            "remember_kind",
            "remember_unknown",
        )
    ):
        supporting = testimony(rows, c.turn + 1, now)
        if supporting:
            recalled = model.understand(text, supporting[-1].relation)
            if (
                recalled
                and recalled.link
                and recalled.confidence >= 0.94
                and recalled.angle
                in ("user_known_hurt", "user_known_kind", "remember_kind", "remember_hurt")
            ):
                reading = recalled
                last = supporting[-1]
            else:
                supporting = ()
    line = c.system.joint_voice.say(reading.angle, variant, c.active_role)
    if not line:
        return
    turn = c.turn + 1
    refs = []
    if supporting:
        refs.extend(row.turn for row in supporting)
    elif reading.link:
        # A chain of short questions must not keep an old speaker alive
        # indefinitely or resurrect witnesses that were since dropped.
        eligible = {item.turn for item in rows if turn - item.turn <= 6 and now - item.created < 240}
        refs.extend(i for i in last.witnesses if i in eligible)
        refs.append(last.turn)
    role = c.active_role
    if role != "none":
        actor = c._origin("actor")
        if actor:
            refs.append(actor)
    refs = tuple(dict.fromkeys([*refs, turn]))
    kind = reading.form
    fields = (reading.owner, reading.target, reading.tone)
    focus = fields
    if len(model.focus) == 4:
        evidence = "question"
        if kind == "state" and fields[:2] == ("user", "user"):
            evidence = "said"
        elif kind in ("report", "attribute", "redirect"):
            evidence = "report"
        focus = (*fields, evidence)
        if kind in ("emotion", "withdraw", "other_hypothesis") or reading.angle == "remember_unknown":
            focus = ()
    op = dict(
        event="conversation",
        turn=turn,
        intent="relationship",
        anchor="relationship",
        angle=reading.angle,
        relation=fields,
        relationship_focus=focus,
        form=kind,
        linked=reading.link,
        origin=last.turn if reading.link else turn,
        discussed=0,
        topics=("affection",),
        confidence=round(reading.confidence, 6),
        bound=True,
        revised=kind in ("repair", "peer_repair", "redirect", "withdraw"),
        revoked=kind in ("peer_repair", "redirect", "withdraw"),
        testimony=tuple(row.turn for row in supporting),
        invited=reading.angle
        in (
            "relation_clarify",
            "user_regard",
            "user_hurt",
            "user_kind",
            "peer_regard",
            "care_other",
            "both_regard",
            "third_hurt",
            "quoted_self",
            "quoted_care",
            "self_possible",
        ),
        executed=False,
    )
    return Recall(line, refs, op)


def describe_relation(op, checks, role):
    owner, target, tone = op["relation"]
    form = op["form"]
    labels = {"agent": "我", "user": "你", "other": "对方", "generic": "一个人"}
    if form == "emotion":
        summary = {
            "cold": "你在问我自己会不会有低落或不安的感受。",
            "warm": "你想知道我会不会感到开心。",
            "none": "你在问我有没有自己的情绪体验。",
        }[tone]
        checks.append("我的状态和反应可以观察，主观感受尚无法核实。")
    elif form == "other_hypothesis":
        summary = "你在设想另一个人可能怎样看待自己。"
    elif form == "withdraw":
        summary = "你更正了先前对你感受的判断，我已撤下那条依据。"
    elif form == "recall_state":
        summary = "你想核对自己有没有谈过对自己的感受。"
        if not op.get("testimony"):
            checks.append("当前能查到的线索里，没有找到仍然有效的亲口陈述。")
    elif form == "item":
        summary = {
            "food": "你在问我喜不喜欢你做的食物。",
            "cooking": "你在问我是否喜欢亲自下厨。",
            "work": "你想知道我怎么看待你的作品。",
            "pastime": "你在问我喜不喜欢自己做这件事。",
        }[target]
    elif form == "report":
        summary = (
            "你转述了别人提到的自爱问题。"
            if target == "speech_self"
            else "你在转述别人说的有关感情的话。"
        )
    elif form == "conditional":
        summary = "你在设想自己不喜欢自己时的情况。"
        checks.append("假设只用于这次讨论。")
    elif form in ("attribute", "redirect"):
        summary = "你提到另一个人对自己的感受。"
        checks.append("这里说的感受属于对方。")
    elif form == "peer_repair":
        summary = "你在澄清先前谈到的是对方。"
    elif form == "refer":
        summary = "你想确认刚才谈到的是谁。"
    elif form == "define":
        summary = "你在问怎样理解爱自己这件事。"
    elif target == "ambiguous":
        summary = "上一句在聊我对自己的感受。这句还不能确定在问谁对谁。"
    elif target == "both":
        summary = "你在比较我怎么看待你和我自己。"
    else:
        subject = labels[owner]
        obj = "自己" if owner == target else labels[target]
        if op["angle"] in ("user_known_kind", "user_known_hurt"):
            summary = (
                "你在问自己是否爱自己，"
                + ("上一轮" if op["origin"] + 1 == op.get("turn", op["origin"] + 1) else "之前")
                + "你谈到了自己的感受。"
            )
            checks.append("只引用你先前的描述，单次感受不足以判断你一直怎样看自己。")
        elif form == "state":
            summary = "你说起了对自己不太满意的感受。" if tone == "cold" else "你在说对自己的接纳。"
        elif form == "how":
            summary = f"你在问{subject}可以怎样善待{obj}。"
        elif form == "why":
            summary = f"你想了解{subject}这样看待{obj}的原因。"
        else:
            summary = f"我理解你在问{subject}怎么看待{obj}。"
        if owner == target:
            checks.append(f"感受者和关注的对象都是{subject}。")
    if op.get("testimony"):
        turns = "、".join(map(str, op["testimony"]))
        checks.append(f"根据第{turns}轮你自己的陈述。")
    elif op["linked"]:
        checks.append(f"这次参考了第{op['origin']}轮的人物关系。")
    if role != "none":
        checks.append("沿用当前角色的口吻。")
    return summary
