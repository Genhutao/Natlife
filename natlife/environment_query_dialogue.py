"""Session-local environmental reports and honest unknown queries.

The model has no live weather feed or outdoor sensor. A direct user report can
establish a reported world state with its source turn. Later questions answer
only from that report and never upgrade it to sensor-observed fact.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

WHEN = r"(?:今天|明天|后天|现在|这会儿|外面|今晚|明晚|这边|你们那儿|你那儿)?"
WEATHER = re.compile(
    rf"^{WHEN}(?:的)?(?:天气|气温|温度|空气质量)(?:怎么样|如何|是什么|大概多少|多少度|好不好)?[？?。.!！]*$"
)
CONDITION = re.compile(
    rf"^{WHEN}(?:会|要|正在|可能)?(?:下雨|下雪|刮风|打雷|变冷|变热)(?:吗|么|了没有|没有)[？?。.!！]*$"
)
TEMP = re.compile(rf"^{WHEN}(?:冷|热)(?:不冷|不热)?(?:(?:吗|么)[？?。.!！]*|[？?])$")
META = re.compile(r"什么意思|怎么翻译|英文|日语|这个|词|字|比喻|故事|台词|如果|要是|假如|听说|预报说")
REPORT = re.compile(
    r"^(?P<when>今天|明天|后天|现在|这会儿|外面|今晚|这边)[，,]?(?P<rest>.+?)[。.!！~～\s]*$"
)
CANONICAL = (
    ("下雨", ("下雨", "雨很大", "小雨", "大雨")),
    ("下雪", ("下雪", "雪很大", "小雪", "大雪")),
    ("刮风", ("刮风", "风很大", "大风")),
    ("打雷", ("打雷", "雷声")),
    ("晴天", ("晴天", "晴了", "放晴")),
    ("阴天", ("阴天", "阴沉")),
    ("多云", ("多云",)),
    ("有雾", ("有雾", "雾霾", "起雾")),
    ("天气好", ("天气真好", "天气很好", "天气不错", "天气好")),
    ("天气不好", ("天气很糟", "天气糟糕", "天气很差", "天气不好")),
    ("冷", ("很冷", "冷起来了", "变冷", "觉得冷", "冷")),
    ("热", ("很热", "热起来了", "变热", "觉得热", "热")),
)
PARTICLES = "了啦呀啊哦呢吧哈。.!！~～?？ "


@dataclass(frozen=True)
class State:
    day: int
    when: str
    condition: str
    turn: int
    text: str


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


UNKNOWN = (
    "你在问{subject}的实时天气。我没有联网天气数据，也没有真实户外传感器，现在无法核实，不能凭空猜。",
    "这是环境信息请求，需要实时天气来源或传感器。我这里没有这些输入，所以只能确认问题，暂时不能回答。",
    "我理解你在问{subject}的天气、气温或降雨情况。当前没有可核验的实时数据，我先保留未知。",
    "这句话需要外部世界的天气证据。我没有真实所在环境，也没有天气接口，不能把推测说成事实。",
)
REPORTS = (
    "记下了。你说{when}{condition}。这是你此刻口头提供的环境报告，我没有用传感器另行核实。",
    "我收到一条环境描述：{when}{condition}。后续只按你亲口报告过的情况使用，不把它当成设备观测。",
    "好，先保存这条会话世界状态：{when}{condition}，来源是第 {turn} 轮你的陈述。",
    "听见了。你报告{when}{condition}；我能保留这句话，但不能确认户外真实情况。",
)


def _clean(value):
    return value.strip().strip(PARTICLES)


def canonical(rest):
    clean = _clean(re.sub(r"^(?:外面|这边)?", "", rest))
    for label, forms in CANONICAL:
        if any(form in clean for form in forms):
            return label
    return ""


def _when(text):
    if any(word in text for word in ("今天", "现在", "这会儿", "外面", "今晚", "这边")):
        return "今天"
    if "明天" in text:
        return "明天"
    if "后天" in text:
        return "后天"
    return "当前"


def _unknown(clean, turn, variant):
    subject = "你那儿" if "你那儿" in clean or "你们那儿" in clean else "当前环境"
    options = tuple(line.format(subject=subject) for line in UNKNOWN)
    return Reading(
        options[int(variant) % len(options)], (int(turn),),
        dict(event="environment_query", domain="weather", observed=False, available=False,
             answered=False, written=False, fixed_persona=False, confidence=0.98), None,
    )


def _query(clean, state, day, turn, variant):
    if not (WEATHER.fullmatch(clean) or CONDITION.fullmatch(clean) or TEMP.fullmatch(clean)):
        return None, state
    when = _when(clean)
    if state is None or state.day != day:
        return _unknown(clean, turn, variant), None
    if when not in ("当前", state.when):
        return _unknown(clean, turn, variant), state
    kind = "general"
    asked = ""
    if "气温" in clean or "温度" in clean or "多少度" in clean:
        kind = "temperature"
    if CONDITION.fullmatch(clean):
        asked = next((word for word in ("下雨", "下雪", "刮风", "打雷", "变冷", "变热") if word in clean), "")
        kind = "condition"
    if TEMP.fullmatch(clean):
        asked = "热" if "热" in clean else "冷"
        kind = "temperature"
    temperature_only = state.condition in ("冷", "热")
    matches = (
        kind == "general"
        or (kind == "temperature" and temperature_only)
        or (kind == "condition" and state.condition == asked)
        or (kind == "temperature" and state.condition == asked)
    )
    if matches:
        options = (
            f"按你第 {state.turn} 轮亲口说的，{state.when}{state.condition}。这是你的报告，我没有用传感器另行核实。",
            f"回查本会话的环境报告：{state.when}{state.condition}，来源第 {state.turn} 轮。能这样回答，但它仍是你提供的信息。",
            f"你刚才报告过{state.when}{state.condition}，所以按这条会话状态回答。模型没有真实户外传感器来验证它。",
            f"关于{state.when}的环境，我只收到你的一条陈述，内容是“{state.condition}”，来源第 {state.turn} 轮；其余情况未知。",
        )
        details = dict(
            event="environment_query", domain="weather", observed=False, reported=True,
            available=True, answered=True, source=state.turn, written=False,
            fixed_persona=False, confidence=0.98,
        )
        return Reading(options[int(variant) % len(options)], (state.turn,), details, state), state
    options = (
        f"你第 {state.turn} 轮只报告了“{state.when}{state.condition}”，没有说明你问的“{asked or '气温'}”，我不能补出没有报告的部分。",
        f"本会话只保存了{state.when}{state.condition}这条用户报告，它不足以回答“{clean}”。缺失的信息仍然未知。",
    )
    details = dict(
        event="environment_query", domain="weather", observed=False, reported=True,
        available=False, answered=False, source=state.turn, written=False,
        fixed_persona=False, confidence=0.97,
    )
    return Reading(options[int(variant) % len(options)], (state.turn,), details, state), state


def step(state, text, day, turn, variant=0):
    if not isinstance(text, str) or not text.strip():
        return state, None
    if state is not None and state.day != day:
        state = None
    clean = text.strip()
    if META.search(clean):
        return state, None
    found = REPORT.fullmatch(clean)
    if found is not None and not clean.endswith(("？", "?")):
        when_raw, rest = found["when"], found["rest"]
        condition = canonical(rest)
        if condition:
            when = "今天" if when_raw in ("今天", "现在", "这会儿", "外面", "今晚", "这边") else when_raw
            state = State(day, when, condition, int(turn), clean)
            options = tuple(line.format(when=when, condition=condition, turn=int(turn)) for line in REPORTS)
            details = dict(
                event="environment_report", domain="weather", observed=False, reported=True,
                available=True, answered=False, source=int(turn), written=False,
                fact_status="user_reported_unverified", fixed_persona=False, confidence=0.98,
            )
            return state, Reading(options[int(variant) % len(options)], (int(turn),), details, state)
    reading, state = _query(clean, state, day, turn, variant)
    return state, reading


def propose(text, turn, variant=0):
    """Stateless unknown fallback retained for callers that only need a question."""
    if not isinstance(text, str) or not text.strip() or META.search(text):
        return None
    clean = text.strip()
    if not (WEATHER.fullmatch(clean) or CONDITION.fullmatch(clean) or TEMP.fullmatch(clean)):
        return None
    return _unknown(clean, turn, variant)
