"""Preserve direct speech, quoted speaker and negation across the next question.

A quoted utterance is evidence that someone said something. It is not an
observed fact. Pronouns inside the quote are bound to the outer speaker where
the syntax permits, and a later yes/no question is checked against the quote's
time, predicate and polarity.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

NAME = r"[\u4e00-\u9fffA-Za-z]{1,6}"
TIME_WORDS = ("明天", "今天", "后天", "今晚", "明晚", "周末", "下周", "到时候")
TIME = "(?:" + "|".join(TIME_WORDS) + ")"
QUOTE = re.compile(
    rf"^(?P<reporter>{NAME})说[：:，,]?\s*[“\"『「](?P<quote>[^”\"』」]{{1,48}})[”\"』」][。.!！]?$"
)
TAIL = re.compile(r"^(?P<who>我|你|他|她|[一-鿿A-Za-z]{1,6}?)(?P<tail>.+)$")
TIME_HEAD = re.compile(rf"^(?P<time>{TIME})(?P<rest>.+)$")
NEG = re.compile(r"^(?:不(?:会|要|能|可以|打算|准备)?|没(?:有)?|未|别)(?P<rest>.+)$")
MODAL = re.compile(r"^(?:会|要|能|可以|将|愿意|打算|准备|应该)(?P<rest>.+)$")
QUERY_END = re.compile(r"^(?:吗|么|呢|[？?])+$")
PARTICLES = "呀啊呢吗嘛么吧。.!！?？ "


@dataclass(frozen=True)
class QuoteState:
    reporter: str
    subject: str
    time: str
    action: str
    negative: bool
    quote: str
    turn: int


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _trim(value):
    return value.strip().strip(PARTICLES)


def _predicate(value):
    clean = _trim(value)
    clock = TIME_HEAD.match(clean)
    time = clock["time"] if clock else ""
    rest = clock["rest"] if clock else clean
    negative = False
    found = NEG.match(rest)
    if found is not None:
        negative, rest = True, found["rest"]
    modal = MODAL.match(rest)
    if modal is not None:
        rest = modal["rest"]
    return time, negative, _trim(rest)


def _bind_quote(reporter, quote):
    clean = _trim(quote)
    if clean.startswith("我"):
        subject, tail = reporter, clean[1:]
    elif clean.startswith("你"):
        subject, tail = "你", clean[1:]
    elif clean.startswith(("他", "她")):
        return None
    else:
        clock = re.search(TIME, clean)
        if clock is None or clock.start() < 1:
            return None
        subject, tail = clean[:clock.start()], clean[clock.start():]
        if not re.fullmatch(NAME, subject) or subject in ("我", "你", "他", "她"):
            return None
    time, negative, action = _predicate(tail)
    if not action:
        return None
    return subject, time, negative, action, clean


def step(state, text, turn, variant=0):
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    found = QUOTE.fullmatch(clean)
    if found is not None:
        reporter, quote = found["reporter"], found["quote"].strip()
        if reporter in ("我", "你", "他", "她"):
            return state, None
        bound = _bind_quote(reporter, quote)
        if bound is None:
            return state, None
        subject, time, negative, action, _ = bound
        binding = (
            f"引号里的“我”指{subject}" if quote.startswith("我")
            else "引号里的“你”按说话对象理解" if quote.startswith("你")
            else f"引语中明确提到的主体是{subject}"
        )
        polarity = "含否定" if negative else "为肯定表述"
        options = (
            f"{reporter}直接说的是「{quote}」。{binding}，{polarity}，核心动作是“{action}”；这是被转述的原话，尚未当作已核实事实。",
            f"我记下的是{reporter}的一句引语「{quote}」。{binding}，原话{polarity}，后续判断要按原话的极性来核对，不能当成现实已经发生。",
            f"这句话保存的是直接引语，说话人是{reporter}，{binding}。原话{polarity}，真假仍未核实。",
            f"外层是{reporter}转述，引号内是一句直接话。{binding}，原话{polarity}；我只保留引语层，不把它写成事实。",
        )
        details = dict(
            event="quoted_statement", action="store_quote", reporter=reporter,
            subject=subject, quoted_time=time, predicate=action, negated=negative,
            quote=quote, relation=quote, modality="reported_quote",
            fact_status="quoted_not_observed", observed=None, answered=False,
            written=False, fixed_persona=False, confidence=0.98,
        )
        state = QuoteState(reporter, subject, time, action, negative, quote, int(turn))
        return state, Reading(options[int(variant) % len(options)], (int(turn),), details, state)

    if state is None or not 0 <= int(turn) - state.turn <= 4:
        return state if state is not None and int(turn) - state.turn <= 4 else None, None
    asked = clean.strip().strip("。.!！?？ ")
    if not asked.endswith(("吗", "么", "呢")):
        return state, None
    asked = re.sub(r"[吗么呢]+$", "", asked)
    if not asked.startswith(state.subject):
        return state, None
    tail = asked[len(state.subject):]
    time, negative, action = _predicate(tail)
    if time and state.time and time != state.time:
        return state, None
    if not action:
        return state, None
    if action != state.action:
        options = (
            f"{state.subject}的原话只能核对“{state.action}”，没有说明“{action}”。我不能把另一项动作套到这句引语上。",
            f"原话里的动作是“{state.action}”，和你问的“{action}”不同。这个区别需要保留。",
        )
        return state, Reading(options[int(variant) % len(options)], (state.turn,), dict(
            event="quoted_statement", action="quote_action_mismatch", reporter=state.reporter,
            subject=state.subject, quote=state.quote, asked_action=action,
            modality="reported_quote", fact_status="quoted_not_observed", observed=None,
            confidence=0.97,
        ), state)
    same = negative == state.negative
    if state.negative and not negative:
        answer = "否定"
    elif not state.negative and not negative:
        answer = "肯定"
    elif state.negative and negative:
        answer = "与你的否定问法一致"
    else:
        answer = "与你的否定问法相反"
    options = (
        f"按{state.subject}自己的原话，引语对“{time or state.time}{state.action}”给出的是{answer}。所以这里按原话回答，但这仍是转述，不是已核实事实。",
        f"回查第 {state.turn} 轮的引语，{state.subject}说的是「{state.quote}」。对你问的“{time or state.time}{state.action}”，引语给出的极性是{answer}；这仍是转述，不能当作已核实事实。",
        f"这要回到被引用的那句话。{state.subject}原话为「{state.quote}」，其中动作“{state.action}”的极性是{answer}。没有新的观察证据，不能升级成现实结论。",
        f"引语层能回答的是{state.subject}当时怎么表述。原话「{state.quote}」对你问的“{time or state.time}{state.action}”呈现为{answer}，但真假仍未被核实。",
    )
    details = dict(
        event="quoted_statement", action="answer_from_quote", reporter=state.reporter,
        subject=state.subject, quoted_time=time or state.time, predicate=state.action,
        asked_negative=negative, quoted_negative=state.negative, polarity_match=same,
        quote=state.quote, relation=state.quote, modality="reported_quote",
        fact_status="quoted_not_observed", observed=None, answered=True, written=False,
        confidence=0.98,
    )
    return state, Reading(options[int(variant) % len(options)], (state.turn,), details, state)
