"""Typed session-local reminder intentions.

The web process has no durable system alarm yet. This module can understand,
answer for, and cancel a reminder request, while keeping delivery status
separate from the user's stated intent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

CN = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
REMIND = re.compile(
    r"^(?:请|麻烦你|你|你能|可以)?(?:在|于)?(?P<when>.+?)(?:要|来|去)?提醒我(?P<action>[^。.!！?？]{1,24})[。.!！]*$"
)
CLOCK = re.compile(r"(?P<hour>[零一二两三四五六七八九十\d]{1,3})点(?:(?P<half>半)|(?P<minute>[零一二三四五六七八九十\d]{1,2})分?)?")
WHEN = re.compile(
    r"^(?P<day>今天|明天|后天|明早|明晚|今晚)?(?P<period>早上|上午|中午|下午|晚上)?(?P<clock>.*)$"
)
CANCEL = re.compile(
    r"^(?:好[，,]?)?(?:取消|不用再?|别再?|算了)(?:那个|这个|刚才的)?提醒(?:了|吧|啦|呀)?[。.!！]*$"
)
ASK_ACT = re.compile(r"^(?:那|那么)?(?:我)?(?:你)?(?:刚才|现在)?(?:让你|要你|让你帮我)?提醒(?:我)?(?:什么|啥)(?:来着|了|呀|啊|吗)?[？?。]*$")
ASK_TIME = re.compile(
    r"^(?:那|那么)?(?P<when>.+?)(?:你)?(?:要|得|需要|该|会)?做(?:什么|啥|哪件事)(?:呀|啊|呢|吗)?[？?。]*$"
)


@dataclass(frozen=True)
class State:
    base_day: int
    target_day: int
    when: str
    period: str
    hour: int
    minute: int
    action: str
    turn: int
    source_text: str
    delivery: str = "unavailable_session_only"
    active: bool = True
    closed_turn: int = 0


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _number(text):
    if text.isdigit():
        return int(text)
    if not text:
        return None
    if "十" in text:
        left, _, right = text.partition("十")
        tens = CN.get(left, 1) if left else 1
        ones = CN.get(right, 0) if right else 0
        return tens * 10 + ones
    if len(text) == 1:
        return CN.get(text)
    return CN.get(text[0], 0) * 10 + CN.get(text[-1], 0)


def parse_when(value):
    raw = value.strip(" ，,。")
    found = WHEN.fullmatch(raw)
    if found is None:
        return None
    day, period, clock = found["day"] or "", found["period"] or "", found["clock"] or ""
    if raw.startswith("明早"):
        day, period = "明天", "早上"
    elif raw.startswith("明晚"):
        day, period = "明天", "晚上"
    elif raw.startswith("今晚"):
        day, period = "今天", "晚上"
    clock_found = CLOCK.fullmatch(clock.strip())
    if clock_found is None:
        return None
    hour = _number(clock_found["hour"])
    minute = 30 if clock_found["half"] else (_number(clock_found["minute"]) if clock_found["minute"] else 0)
    if hour is None or minute is None or not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return None
    offset = {"今天": 0, "": 0, "明天": 1, "后天": 2}.get(day)
    if offset is None:
        return None
    return day or "今天", period, hour, minute, offset


def _clock(hour, minute, period):
    return f"{period}{hour:02d}:{minute:02d}"


def _not_scheduled_text(state, variant):
    options = (
        f"我理解你是想让我在{state.when}{state.period}{state.hour:02d}:{state.minute:02d}提醒你{state.action}。我已保存这条会话内意图，但网页还没有系统级闹钟，连接关闭后不会触发，所以不能说已经设置成功。",
        f"这条请求是{state.when}提醒你{state.action}。时间、动作和来源第 {state.turn} 轮已经记下；当前只有会话内意图，没有可持久触发的定时器。",
        f"我听见了，你要我在{state.when}提醒你{state.action}。我能保留这条短期计划，但本地系统提醒尚未接入，目前不能假装已经送达闹钟。",
        f"先保留原始意图：{state.when}提醒{state.action}，来源第 {state.turn} 轮。状态是“已理解但未设置系统提醒”，不是“已完成”。",
    )
    return options[int(variant) % len(options)]


def _details(event, action, state=None, **extra):
    data = dict(event=event, action=action, written=False, fixed_persona=False, confidence=0.98)
    if state is not None:
        data.update(
            reminder_time=f"{state.when}{state.period}{state.hour:02d}:{state.minute:02d}",
            reminder_action=state.action,
            delivery=state.delivery,
        )
    data.update(extra)
    return data


def step(state, text, day, turn, variant=0):
    if not isinstance(text, str) or not text.strip():
        return state, None
    if state is not None and day < state.base_day:
        state = None
    clean = text.strip()
    if CANCEL.fullmatch(clean):
        if state is None:
            return None, Reading("现在没有可取消的会话内提醒。", (int(turn),), _details("reminder", "absent"), None)
        if not state.active:
            return state, Reading(
                f"第 {state.closed_turn} 轮已经取消过{state.when}提醒你{state.action}，现在没有第二次需要取消的提醒。",
                (state.closed_turn,), _details("reminder", "already_cancelled", state, answered=True), state,
            )
        closed = replace(state, active=False, delivery="cancelled", closed_turn=int(turn))
        return closed, Reading(
            f"好，取消{state.when}提醒你{state.action}这条会话内意图。它没有进入系统级闹钟。",
            (state.turn,), _details("reminder", "cancel", closed, previous_source=state.turn,
                                     cancelled_turn=int(turn)), closed,
        )
    found = REMIND.fullmatch(clean)
    if found is not None:
        when_raw, action = found["when"], found["action"].strip(" ，,")
        parsed = parse_when(when_raw)
        if parsed is not None and action and not re.search(r"什么意思|翻译|如果|要是|他说|她说|故事", clean):
            day_word, period, hour, minute, offset = parsed
            state = State(
                day, day + offset, day_word, period, hour, minute, action,
                int(turn), clean, "unavailable_session_only",
            )
            return state, Reading(
                _not_scheduled_text(state, variant), (int(turn),),
                _details("reminder", "store_intent", state, intent_saved=True,
                         target_day=state.target_day, delivery=False), state,
            )
    if state is None:
        return None, None
    if not state.active:
        if ASK_ACT.fullmatch(clean) or ASK_TIME.fullmatch(clean):
            return state, Reading(
                f"那条{state.when}提醒你{state.action}的会话内意图已在第 {state.closed_turn} 轮取消，现在没有待执行事项。",
                (state.turn, state.closed_turn), _details("reminder", "recall_cancelled", state,
                                                           answered=True, source=state.turn,
                                                           cancelled_turn=state.closed_turn), state,
            )
        return state, None
    if ASK_ACT.fullmatch(clean):
        return state, Reading(
            f"回查第 {state.turn} 轮，你让我在{state.when}{state.period}{state.hour:02d}:{state.minute:02d}提醒你{state.action}。这仍只是会话内意图，系统提醒未设置。",
            (state.turn,), _details("reminder", "recall_action", state, answered=True, source=state.turn), state,
        )
    asked = ASK_TIME.fullmatch(clean)
    if asked is not None:
        parsed = parse_when(asked["when"])
        if parsed is not None:
            day_word, period, hour, minute, offset = parsed
            target = day + offset
            period_ok = not period or period == state.period
            match = target == state.target_day and hour == state.hour and minute == state.minute and period_ok
            if match:
                return state, Reading(
                    f"按你第 {state.turn} 轮的原话，{state.when}{state.period}{state.hour:02d}:{state.minute:02d}要做的是：提醒你{state.action}。这是会话内提醒意图，系统级提醒仍未设置。",
                    (state.turn,), _details("reminder", "recall_time", state, answered=True, source=state.turn), state,
                )
            return state, Reading(
                f"我只记下了{state.when}{state.period}{state.hour:02d}:{state.minute:02d}提醒{state.action}，你问的时间与它不一致，不能套过去。",
                (state.turn,), _details("reminder", "time_mismatch", state, answered=False, source=state.turn), state,
            )
    return state, None
