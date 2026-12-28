"""Translate verified episodic observations into public utterances and evidence."""

from dataclasses import dataclass, replace
from datetime import date
import re

from .occasion_bank import Diary, Focus

NAMES = dict(
    person="同伴",
    place="地点",
    food="吃的东西",
    activity="做的事",
    feeling="心情",
    weather="天气",
    period="时段",
    day="日期",
    food_family="食物类别",
    activity_family="活动类别",
)


@dataclass(frozen=True)
class Recall:
    text: str
    sources: tuple
    details: dict

    def report(self):
        return self.details


FIELD_QUERY = (
    ("person", re.compile(r"和谁|跟谁|谁一起|谁陪|一起.{0,14}人是谁|的人是谁|同伴是谁|同谁")),
    ("place", re.compile(r"在哪儿|在哪里|在哪|什么地方|哪个地方")),
    ("food", re.compile(r"吃了?什么|吃的(?:东西|食物)?(?:是什么)?|食物(?:是)?什么|吃的啥")),
    ("activity", re.compile(r"做了什么|干了什么|发生(?:了)?什么|哪件事|什么事")),
    ("feeling", re.compile(r"感受|心情|感觉怎么样|觉得怎么样")),
    ("weather", re.compile(r"天气|下雨还是|晴天还是|下雪还是|什么天气")),
)
FIELD_LABEL = dict(person="同伴", place="地点", food="食物", activity="活动", feeling="感受", weather="天气")
HABIT_QUERY = (
    ("food", re.compile(r"我(?:最常|常常|经常|通常|总是|老是|习惯|常|平时(?:常|多)?)(?:吃|选|点|爱吃的?|喜欢吃的?)?(?:的)?(?:是)?(?:什么|啥)")),
    ("place", re.compile(r"我(?:最常|常常|经常|通常|总是|平时|老是|常)(?:去|到)(?:的)?(?:是)?(?:哪里|哪儿|哪)")),
    ("person", re.compile(r"我(?:最常|常常|经常|通常|总是|平时|老是|常)(?:和|跟)(?:谁|哪些人)(?:一起)?(?:吃|去|玩)?")),
    ("activity", re.compile(r"我(?:最常|常常|经常|通常|总是|平时|老是|常)(?:做|干|玩)(?:的)?(?:是)?(?:什么|啥)")),
    ("feeling", re.compile(r"我(?:通常|一般|常常|经常)(?:的)?(?:心情|感受)(?:是)?(?:什么|怎么样)")),
)


def habit_request(text):
    for field, pattern in HABIT_QUERY:
        if pattern.search(text or ""):
            return field
    return None


def requested_fields(text):
    hits = []
    for field, pattern in FIELD_QUERY:
        match = pattern.search(text or "")
        if match:
            hits.append((match.start(), field))
    return tuple(field for _, field in sorted(hits))


def compound_answer(model, state, outcome, text, fallback=None):
    fields = requested_fields(text)
    if len(fields) < 2 or state is None or state.focus is None or state.focus.episode < 1:
        return None
    number = state.focus.episode - 1
    if not 0 <= number < len(state.rows):
        return None
    row = state.rows[number]
    values = {c.field: model.decode(c) for c in row.cells if c.field in fields and c.witnesses}
    if set(fields) - set(values):
        return None
    parts = []
    for field in fields:
        parts.append(f"{FIELD_LABEL[field]}{values[field]}")
    if outcome is not None:
        details = dict(
            event="answer", field=outcome.field, field_value=outcome.value,
            confidence=outcome.trust, probes=outcome.probes, visits=outcome.visits,
            discovered=outcome.discovered, trace=outcome.trace, revised=outcome.displaced,
            habit=False,
        )
        sources = outcome.sources
    elif fallback is not None:
        details = dict(fallback.report())
        sources = fallback.sources
    else:
        return None
    details.update(action="compound", fields=values, multi_field=True)
    return Recall("那次是" + "，".join(parts) + "。", sources, details)


def resolve(model, diary, text, day, turn, *, background=False):
    """Carry a verified observation across an elliptical change of target.

    The source id is a short-lived address. Intervening speech, a change of
    day or an expired observation prevents following that pointer.
    """
    from .tease_dialogue import classify as classify_tease

    if classify_tease(text) is not None:
        current = (model.advance(diary, day, turn) if diary is not None
                   else Diary(turn=turn, day=day))
        return replace(current, focus=None, previous=0, pending=None), None
    from .salient_memory import statement as salient_statement

    if salient_statement(text):
        return model.step(
            diary, text, day, turn, threshold=0.55, mode="walk",
            batch=3, budget=1 if background else 12,
        )
    intent, confidence = model.pivot.decide(text)
    current = model.advance(diary, day, turn)
    budget = 1 if background else 12
    if getattr(model, "verify", None) is not None:
        from .occasion_verify import resolve as verify_resolve

        checked = verify_resolve(model, current, text, budget)
        if checked is not None:
            return checked
    empty = replace(current, focus=None, previous=0)
    if getattr(model, "hint", None) is not None:
        from .occasion_hint_index import associate

        resolved = associate(model, current, text, intent, confidence, budget)
        if resolved is not None:
            return resolved
    if intent == "unrelated" or confidence < 0.7:
        return empty, None
    if intent == "new":
        return model.step(diary, text, day, turn, threshold=0.78, mode="walk", batch=3, budget=budget)
    if current.focus and current.focus.habit:
        return empty, None
    origin = current.focus.episode if current.focus else current.previous
    row = next((x for x in current.rows if x.turn == origin), None)
    if row is None:
        if not current.focus:
            return empty, None
        anchors = current.focus.anchors
    else:
        anchors = row.cells
    focus = Focus(intent, tuple(c for c in anchors if c.field != intent), turn, day)
    return model.answer(current, focus, budget=budget)


def hear(model, diary, text, day, turn, *, available=True, forget=False, background=False):
    """Only a live, admissible user utterance can become a witnessed event."""
    if not available:
        return (replace(diary, focus=None, previous=0, pending=None) if diary else None), None
    diary = Diary() if forget else diary
    state, out = resolve(model, diary, text, day, turn, background=background)
    if out is not None and out.status == "record":
        row = state.rows[-1]
        facts = [c for c in row.cells if c.field != "day"]
        if not any(c.field in ("activity", "food") for c in facts) and len(facts) < 2:
            return (replace(diary, focus=None, previous=0, pending=None) if diary else None), None
    if not background and state.pending:
        state = replace(state, pending=None)
    return state, present(model, state, out)


def present(model, state, out):
    if getattr(model, "verify", None) is not None:
        from .occasion_verify import present as verify_present

        checked = verify_present(model, state, out)
        if checked is not None:
            return checked
    day, turn = state.day, state.turn
    if out is None:
        return None
    details = dict(
        event=out.status,
        field=out.field,
        confidence=out.trust,
        probes=out.probes,
        visits=out.visits,
        discovered=out.discovered,
        trace=out.trace,
        revised=out.displaced,
        habit=bool(state.focus and state.focus.habit),
    )
    if out.status in ("record", "append", "amend"):
        row = state.rows[-1]
        facts = [c for c in row.cells if c.field != "day"]
        values = [model.decode(c) for c in facts if c.witnesses[-1] == turn]
        if not values:
            return None
        note = "更正了" if out.status == "amend" else "这次我记下了"
        message = note + "「" + "、".join(values) + "」。"
    elif out.status == "answer":
        value = out.value
        if out.field == "day":
            when = int(value)
            delta = day - when
            value = (
                ("今天", "昨天", "前天")[delta] if 0 <= delta < 3 else date.fromordinal(when).isoformat()
            )
        message = ("几次提到的都是" if details["habit"] else "那次是") + value + "。"
    elif out.status == "budget" and state.pending is not None and state.rows:
        message = "还没把那次经历和其他几次分清楚，我再想想。"
    elif out.status == "ambiguous" and out.alternatives:
        hints = "或".join(NAMES[x] for x in out.alternatives[:2])
        message = f"有几次都对得上。还记得当时的{hints}吗？"
    elif state.rows and (state.focus.anchors or state.focus.habit):
        message = (
            "还不足以确定这是平时的习惯。"
            if state.focus.habit
            else "暂时没想起能对上的记录。还能给我一点线索吗？"
        )
    else:
        return None
    return Recall(message, out.sources, details)
