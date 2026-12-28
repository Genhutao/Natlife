"""Typed short-lived understanding of explicitly ordered instructions.

A procedure records requested steps, not evidence that any step occurred.
Queries about order are answerable from this state; completion queries report
the presence or absence of a request and keep execution status unknown.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

LEAD = re.compile(r"^(?:(?:请)?你?|麻烦)?(?:先|首先)")
LEAD_STEP = re.compile(r"^(?:然后|接着|随后|之后|再|最后|最终|并且|还要|再接着)+")
BANNED = re.compile(r"什么|怎么|哪|吗|呢|如果|假如|[“”\"「」]")
LAST = re.compile(r"^(?:(?:那|那么)?(?:最后|最终)(?:一件|一步|那件|那个)?(?:事|动作|步骤)?(?:是|做|要做什么|做什么|是什么|呢|吗)?|(?:哪一?件(?:事|动作)?|哪一个?步骤|哪一步)(?:是|要)?(?:放在)?最后(?:做|执行|是)?)[呀啊呢吗？?。]*$")
FIRST = re.compile(r"^(?:那|那么)?(?:第一|最先|开头)(?:件|一步|那件|步骤)?(?:事|动作)?(?:是|做|做什么|是什么|呢|吗)?[呀啊？?。]*$")
ALL = re.compile(r"^(?:那|那么)?(?:整个|完整|具体)?(?:顺序|步骤)(?:是什么|怎么样|呢|吗)?[呀啊？?。]*$")
STATUS = re.compile(r"^(?:你)?(?:已经|现在|刚才)?(?P<action>[^，,。；;！？?]{1,24}?)(?:了)?(?:吗|么|没有)[呀啊？?。]*$")
OBJECT = r"窗帘|窗户|窗|电灯|灯|房门|门|空调|风扇|水龙头|电视|电脑"
VERB = r"打开|关掉|关上|关闭|锁好|锁上|拉开|开|关|锁"
OBJECT_VERB = re.compile(rf"^(?:把|将)?(?P<obj>{OBJECT})(?:给)?(?P<verb>{VERB})$")
VERB_OBJECT = re.compile(rf"^(?P<verb>{VERB})(?P<obj>{OBJECT})$")


@dataclass(frozen=True)
class Step:
    action: str
    order: int

    def concrete(self):
        return concrete(self.action)


@dataclass(frozen=True)
class ProcedureState:
    raw: str
    steps: tuple[Step, ...]
    turn: int
    day: int


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _trim(value):
    return value.strip().strip("，,。；;！!？? ")


def _clean_action(value):
    value = _trim(value)
    value = LEAD_STEP.sub("", value)
    value = re.sub(r"^(?:请你?|麻烦)", "", value)
    return _trim(value)


def parse(text):
    if not isinstance(text, str) or not text.strip():
        return None
    clean = text.strip()
    found = LEAD.match(clean)
    if found is None or BANNED.search(clean):
        return None
    body = _trim(clean[found.end():])
    if not body:
        return None
    actions = []
    if re.search(r"[，,；;]", body):
        parts = [_trim(part) for part in re.split(r"[，,；;]", body) if _trim(part)]
        if len([part for part in parts if part]) < 2:
            return None
        connector_seen = False
        for i, part in enumerate(parts):
            action = _clean_action(part)
            if action != part or re.match(r"^(?:最后|最终|然后|接着|随后|之后|再|并且|还要)", part):
                connector_seen = connector_seen or i > 0
            if not action or BANNED.search(action):
                return None
            actions.append(action)
        if not connector_seen:
            return None
    else:
        joined = re.fullmatch(r"(?P<first>.{1,24}?)(?:然后|接着|随后|之后|再)(?P<second>.{1,24}?)(?:最后|最终)(?P<last>.{1,24})", body)
        if joined is None:
            return None
        actions = [_trim(joined["first"]), _trim(joined["second"]), _trim(joined["last"])]
        if any(not action or BANNED.search(action) for action in actions) or len(set(actions)) != len(actions):
            return None
    if len(actions) < 2 or len(actions) > 8:
        return None
    return actions


def concrete(action):
    value = _trim(action)
    value = re.sub(r"^(?:你|我|请|已经|现在|刚才|把|将)*", "", value)
    value = value.replace("一下", "").replace("好", "好") if value.endswith("一下") else value
    for pattern in (OBJECT_VERB, VERB_OBJECT):
        found = pattern.fullmatch(value)
        if found is None:
            continue
        obj = found["obj"]
        obj = "窗户" if obj == "窗" else ("灯" if obj == "电灯" else ("门" if obj == "房门" else obj))
        verb = found["verb"]
        if verb in ("打开", "开", "拉开"):
            kind = "open"
        elif verb in ("关掉", "关上", "关闭", "关"):
            kind = "close"
        elif verb in ("锁好", "锁上", "锁"):
            kind = "lock"
        else:
            continue
        return obj, kind
    return None


def step(state, text, day, turn, variant=0):
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    live = state is not None and day - state.day <= 2 and 0 <= turn - state.turn <= 8
    if not live:
        state = None
    v = int(variant) % 4

    if state is not None and LAST.fullmatch(clean):
        last = state.steps[-1]
        options = (
            f"你刚才把「{last.action}」放在最后一步。这里只保存了顺序，是否已经执行还没有反馈。",
            f"最后一项是「{last.action}」。我能回查指令顺序，不能据此说它已经做完。",
            f"按你给的步骤，最后执行的是「{last.action}」。当前只知道要求，不知道完成状态。",
            f"最后一步是「{last.action}」，来源是你刚才那条指令。执行结果仍然未知。",
        )
        return state, Reading(options[v], (state.turn,),
            dict(event="procedure", action="recall_last", step=last.action, order=last.order,
                 executed=False, status="unknown", written=False, confidence=0.99), None)
    if state is not None and FIRST.fullmatch(clean):
        first = state.steps[0]
        return state, Reading(
            f"第一步是「{first.action}」。我只理解了顺序，还没有执行反馈。", (state.turn,),
            dict(event="procedure", action="recall_first", step=first.action, order=1,
                 executed=False, status="unknown", written=False, confidence=0.99), None
        )
    if state is not None and ALL.fullmatch(clean):
        line = " → ".join(step.action for step in state.steps)
        return state, Reading(
            f"你给的顺序是：{line}。这是已理解的指令，不代表已经执行。", (state.turn,),
            dict(event="procedure", action="recall_order", steps=[step.action for step in state.steps],
                 executed=False, status="unknown", written=False, confidence=0.99), None
        )
    if state is not None:
        status = STATUS.fullmatch(clean)
        asked = concrete(status["action"]) if status is not None else None
        if asked is not None:
            obj, kind = asked
            matches = [step for step in state.steps if step.concrete() == asked]
            opposite = {"open": "close", "close": "open"}.get(kind)
            opposed = [step for step in state.steps if step.concrete() == (obj, opposite)] if opposite else []
            if matches:
                hit = matches[0]
                options = (
                    f"你的步骤里有「{hit.action}」，但没有执行回执。我只能确认你要求过，不能确认现在已经完成。",
                    f"指令中确实有「{hit.action}」这一步。完成与否仍是未知，不能把要求当结果。",
                    f"我查到相同要求是「{hit.action}」。目前没有「已完成」的观察，所以回答只能是尚未确认。",
                    f"步骤包含「{hit.action}」，来源是你刚才的指令。是否实际做过，需要通过结果或设备反馈核实。",
                )
                details = dict(event="procedure", action="requested_status_unknown", step=hit.action, order=hit.order,
                               executed=False, requested=True, status="unknown", written=False, confidence=0.99)
            elif opposed:
                hit = opposed[0]
                options = (
                    f"你要求的是「{hit.action}」，不是「{obj}{'打开' if kind == 'open' else '关闭'}」。而且是否已经完成仍没有反馈。",
                    f"步骤里相反的动作是「{hit.action}」。我没有看到执行结果，不能把它翻成已经{'打开' if kind == 'open' else '关闭'}。",
                    f"指令要求「{hit.action}」，没有要求相反动作。实际完成状态也未提供。",
                    f"不能确认你问的这项已完成。刚才保存的请求是「{hit.action}」，两者方向不同。",
                )
                details = dict(event="procedure", action="opposite_status_unknown", asked=[obj, kind],
                               requested=hit.action, order=hit.order, executed=False, status="unknown",
                               written=False, confidence=0.99)
            else:
                return state, Reading(
                    f"刚才的有序步骤里没有要求「{status['action']}」。不能把别的动作当成它已经完成。",
                    (state.turn,), dict(event="procedure", action="unrequested_status", asked=status["action"],
                                        executed=False, status="not_requested", written=False, confidence=0.98), None
                )
            return state, Reading(options[v], (state.turn,), details, None)

    actions = parse(clean)
    if actions is None:
        return state, None
    steps = tuple(Step(action, i + 1) for i, action in enumerate(actions))
    state = ProcedureState(clean, steps, int(turn), int(day))
    chain = " → ".join(f"{i + 1}. {action}" for i, action in enumerate(actions))
    options = (
        f"我理解这是有序步骤：{chain}。顺序已经记住，当前还没有执行或完成回执。",
        f"我拆成 {len(actions)} 项要求：{chain}。这只是指令理解，不会把“要求做”说成“已经做”。",
        f"这条指令有明确先后关系：{chain}。我会保留顺序和来源，执行状态保持未知。",
        f"先看顺序：{chain}。我能回答哪项在前、哪项在后，但不能假称动作已经发生。",
    )
    reading = Reading(options[v], (int(turn),),
        dict(event="procedure", action="store", steps=actions, count=len(actions),
             executed=False, status="unknown", written=False, confidence=0.99), state)
    return state, reading
