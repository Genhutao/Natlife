"""Arbitrate disjoint learned affect and discourse actions. Only typed outputs cross this boundary."""

from .dialogue_state import MOODS, ROLES

NAMES = dict(
    sad="难过",
    hurt="委屈",
    angry="生气",
    nervous="紧张",
    worried="担心",
    afraid="害怕",
    lonely="孤独",
    happy="开心",
    relieved="松了口气",
    tired="疲惫",
    calm="平静",
)


def prioritize_self_affect(model, trace, text, turn, day):
    """Return True when a high-confidence self mood should own the reply.

    The event is still eligible for diary recording. This check only prevents a
    generic event acknowledgement from suppressing the trained affect voice.
    """
    if model is None or not text:
        return False
    _, decision = model.step(trace, text, turn, day)
    return (
        bool(decision.active)
        and decision.action == "empathize"
        and decision.user in NAMES
        and decision.request in ("plain", "listen", "advice")
        and decision.preference != "silence"
        and decision.confidence >= 0.90
    )


def grounded_question(d):
    """A question reading an existing participant slot cannot assert a new mood."""
    if d.action != d.request or not d.sources or d.confidence < 0.90:
        return False
    slots = {"ask_self": (0,), "ask_other": (1,), "compare": (0, 1)}.get(d.action)
    if not slots or any(change in ("copy", "current") for change in d.change[:2]):
        return False
    return all(
        d.change[i] == "retain" and d.salience[i] >= 0.5 and (d.user, d.peer)[i] != "unknown"
        for i in slots
    )


def eligible(d, out, change, act):
    if not d.active or d.action in ("pass", "silence"):
        return False
    if act in (*ROLES[1:], "role_exit", "silence", "pause", "bye") or out.get("role", "none") != "none":
        return False
    if change is not None and change.response is not None and change.response.evidence != "dialogue":
        return False
    if d.action in ("exchange", "affect_history"):
        return d.confidence >= 0.90 and d.preference != "silence"
    social = out.get("social") or {}
    request = social.get("request", "plain")
    if request not in ("plain", "listen", "advice", "silence"):
        # A caution about mixing speakers can also be a direct question.
        # Keep corrections and the other independent speech acts intact.
        return request in ("deny", "understand") and grounded_question(d)
    if d.action in ("ask_self", "ask_other", "compare", "clarify"):
        return d.request in ("ask_self", "ask_other", "compare", "clarify") and (
            d.confidence >= 0.90 or bool(d.sources)
        )
    if d.action in ("advice", "listen"):
        return (
            d.request in ("advice", "listen", "continue")
            or d.preference == "listen"
            and d.user != "unknown"
        )
    if change and change.response:
        return False
    if d.action == "acknowledge_other":
        return d.peer != "unknown" and d.change[1] in ("copy", "current") and d.confidence >= 0.92
    return (
        d.action == "empathize"
        and act in (*MOODS[1:], "other")
        and d.user != "unknown"
        and d.confidence >= 0.90
    )


def evidence(data, before, after, text, day, refs, checks):
    pieces = []
    for i, key in enumerate(("user", "peer")):
        if data["salience"][i] >= 0.5 and data[key] in NAMES:
            pieces.append(("你" if i == 0 else "对方") + "的感受可能是" + NAMES[data[key]])
    if data["salience"][2] >= 0.5 and data["preference"] == "listen":
        pieces.append("你希望我先听你说")
    if data["action"] == "advice":
        pieces.append("你现在想听建议")
    summary = (
        "我理解的是，" + "，".join(pieces) + "。"
        if pieces
        else "我在核对这份感受属于谁，以及你希望我怎样回应。"
    )
    if not refs and data["action"] == "clarify":
        summary = "我还没有足够的线索确定当事人的感受，先向你确认。"
    if data["action"] == "exchange":
        summary = "这轮是在征求发问或倾诉的许可。"
    elif data["action"] == "affect_history":
        summary = (
            "我对照了前后的情绪记录和各自的来源。"
            if refs
            else "现有记录不足以确定是谁或心情怎样变化。"
        )
    prior = getattr(before, "affect_trace", None)
    if text and prior is not None and any(n < after.turn for n in refs) and not after.turn <= prior.turn:
        _, no_history = before.system.affective.step(None, text, after.turn, day.toordinal())
        if any(getattr(no_history, k) != data[k] for k in ("action", "user", "peer", "preference")):
            checks.append("撤去先前的情绪与倾听记录后，本轮的判断发生了变化。")
    return summary
