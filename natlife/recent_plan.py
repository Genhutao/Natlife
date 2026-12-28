"""Short-lived structured memory for explicit near-future plans within a conversation."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

SLOTS = ("明天晚上", "明晚", "今晚", "早饭", "早餐", "午饭", "午餐", "晚饭", "晚餐", "夜宵", "早上", "中午", "下午", "晚上", "明天", "周末", "下周")
SLOT_MAP = {
    "早饭": "早上", "早餐": "早上", "早上": "早上",
    "午饭": "中午", "午餐": "中午", "中午": "中午",
    "晚饭": "晚上", "晚餐": "晚上", "晚上": "晚上", "今晚": "晚上", "夜宵": "晚上",
    "下午": "下午", "周末": "周末", "下周": "下周", "明天": "明天", "明晚": "明天晚上",
}
SLOT_ALT = "|".join(SLOTS)
PLAN = re.compile(
    rf"^(?:我)?(?P<slot>{SLOT_ALT})?(?:我)?"
    rf"(?P<mode>打算|准备|计划|想要|要|想)(?P<body>[^，。；！？!?]{{1,32}})$"
)
CANCEL = re.compile(
    rf"^(?:我)?(?P<slot>{SLOT_ALT})?"
    r"(?:不打算|不准备|取消|不想|不要|不去了|算了)(?P<body>[^，。；！？!?]{0,24})$"
)
QUERY = re.compile(
    rf"^(?:那|我)?(?P<slot>{SLOT_ALT})(?:的)?"
    r"(?:(?P<mode>打算|准备|计划|想要|想|要)(?:做|吃|喝|去|干)?(?P<ask>什么|啥|哪样)?|呢|怎么样)"
    r"(?:呀|啊|呢|吗|嘛)?[？?。！!]*$"
)
BAD_BODY = re.compile(r"什么|啥|哪|吗|呢|吧|好不好|行不行")
BODY_SLOT = re.compile(rf"^(?P<slot>{SLOT_ALT})")


@dataclass(frozen=True)
class Plan:
    slot: str
    mode: str
    body: str
    turn: int
    day: int


@dataclass(frozen=True)
class RecentPlan:
    rows: tuple[Plan, ...] = ()


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _clauses(text):
    return [x.strip() for x in re.split(r"[，,。；;！？!?\n]+", text or "") if x.strip()]


def _slot(value, default=""):
    if not value:
        return default
    return SLOT_MAP.get(value, value)


def step(state, text, day, turn, variant=0):
    state = RecentPlan() if state is None else state
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()

    query = QUERY.fullmatch(clean)
    if query is not None:
        wanted = _slot(query["slot"])
        live = [row for row in state.rows if day - row.day <= 2]
        hit = next((row for row in reversed(live) if row.slot == wanted), None)
        if hit is not None:
            label = (hit.slot + " " if hit.slot else "") + hit.mode + hit.body
            options = (
                f"你刚才说过，{label}。",
                f"我记着你的计划：{label}。",
                f"按你刚才的话，{label}。",
                f"你提到过，{label}。",
            )
            reading = Reading(
                options[int(variant) % len(options)],
                (hit.turn,),
                dict(event="recent_plan", action="recall", slot=hit.slot, mode=hit.mode,
                     body=hit.body, source_turn=hit.turn, provisional=True, confidence=0.99),
                None,
            )
            return replace(state, rows=tuple(live)), reading

    rows = [row for row in state.rows if day - row.day <= 2]
    for clause in _clauses(clean):
        if QUERY.fullmatch(clause):
            continue
        cancelled = CANCEL.fullmatch(clause)
        if cancelled is not None:
            slot = _slot(cancelled["slot"])
            if slot:
                rows = [row for row in rows if row.slot != slot]
            else:
                remainder = cancelled["body"].removesuffix("了")
                match = [i for i, row in enumerate(rows) if remainder and remainder in row.body]
                if match:
                    rows.pop(match[-1])
                elif rows:
                    rows.pop()
            continue
        found = PLAN.fullmatch(clause)
        if found is None:
            continue
        mode, body = found["mode"], found["body"].strip()
        slot = _slot(found["slot"])
        if not slot:
            first = BODY_SLOT.match(body)
            if first is not None:
                slot = _slot(first["slot"])
                body = body[first.end():].strip()
            elif clause.startswith("我"):
                slot = "接下来"
        if not body or BAD_BODY.search(body):
            continue
        rows = [row for row in rows if row.slot != slot]
        rows.append(Plan(slot, mode, body, int(turn), int(day)))
    return RecentPlan(tuple(rows)), None
