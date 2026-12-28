"""Explicit contrast corrections replace the prior event and preserve the corrected fact."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

CORRECTION = re.compile(
    r"^(?:我)?(?P<day>今天|昨天|前天)?(?:不是|并非)(?P<verb>吃|喝)了?"
    r"(?P<wrong>[^，,。；;！？!?]{1,16})[，,](?:而是|其实是|是)"
    r"(?:(?P<verb2>吃|喝))?了?(?P<right>[^，,。；;！？!?]{1,16})[。.!！]*$"
)


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def parse(text):
    if not isinstance(text, str):
        return None
    found = CORRECTION.fullmatch(text.strip())
    if found is None:
        return None
    verb = found["verb"]
    verb2 = found["verb2"] or verb
    if verb != verb2:
        return None
    wrong, right = found["wrong"].strip(), found["right"].strip()
    if not wrong or not right or wrong == right or "什么" in wrong or "什么" in right:
        return None
    day = found["day"] or ""
    return dict(day=day, verb=verb, wrong=wrong, right=right,
                statement=f"我{day}{verb}了{right}。", field="food")


def apply(model, diary, text, day, turn, variant=0):
    change = parse(text)
    if change is None:
        return diary, None
    target = day - {"": 0, "今天": 0, "昨天": 1, "前天": 2}[change["day"]]
    original_rows = () if diary is None else diary.rows
    rows = []
    for row in original_rows:
        same = row.happened == target
        wrong = same and any(c.field == "food" and model.decode(c) == change["wrong"] for c in row.cells)
        if wrong and all(c.field in ("food", "period", "day", "activity") for c in row.cells):
            continue
        rows.append(row)
    if diary is not None:
        diary = replace(diary, rows=tuple(rows), focus=None, previous=0, pending=None, postings=None)
    from .occasion_dialogue import hear as hear_occasion

    state, outcome = hear_occasion(
        model, diary, change["statement"], day, turn, available=True,
        background=False,
    )
    if outcome is None or outcome.details.get("event") not in ("record", "append", "amend"):
        return diary, None
    day_word = change["day"] or "这次"
    label = f"{day_word}{change['verb']}的是{change['right']}"
    options = (
        f"你是说{label}，不是{change['wrong']}。我按{change['right']}记下这次更正。",
        f"明白，旧说法里的{change['wrong']}不算。我记住{label}。",
        f"这次改口我听见了：{change['verb']}的是{change['right']}，不是{change['wrong']}。",
        f"我把刚才的{change['wrong']}更正成{change['right']}，并保留原轮来源。",
    )
    details = dict(event="event_correction", action="correct", field=change["field"],
                   negated=change["wrong"], corrected=change["right"], day=change["day"] or "今天",
                   corrected_old=bool(len(rows) < len(original_rows)),
                   provisional=False, confidence=0.99)
    reading = Reading(options[int(variant) % len(options)], (int(turn),), details, None)
    return state, reading
