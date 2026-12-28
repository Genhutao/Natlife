"""Move an existing episodic weight row to a corrected occurrence date.

The old row and its stale habit support are replaced, never kept alongside the
new row. The corrected event retains the original lexical cells, adds the
correction witness, and writes a new numeric day address.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

DAYS = {
    "今天": 0, "今日": 0, "今儿": 0,
    "昨天": 1, "昨日": 1, "昨儿": 1, "昨儿个": 1,
    "前天": 2, "前日": 2,
    "大前天": 3, "大前日": 3, "上前天": 3,
}
PERIODS = {
    "清早": "早上", "早晨": "早上", "早上": "早上", "一早": "早上", "上午": "早上",
    "中午": "中午", "午间": "中午", "正午": "中午",
    "下午": "下午", "午后": "下午",
    "傍晚": "晚上", "晚上": "晚上", "晚饭": "晚上",
    "深夜": "深夜", "半夜": "深夜", "夜里": "深夜", "凌晨": "深夜",
}
DAY = "|".join(sorted(DAYS, key=len, reverse=True))
PERIOD = "|".join(sorted(PERIODS, key=len, reverse=True))
MISTAKE = r"(?:记混|记错|说混|说错|弄混|弄错|想混)"
NEW_FIRST = re.compile(
    rf"^(?:等等|慢着|不对|更正一下|纠正一下)?[，,]?(?:我)?(?:刚才)?(?:{MISTAKE}了)?[，,]?"
    rf"是(?P<newday>{DAY})(?P<newperiod>{PERIOD})?(?:吃|喝|去|见|做)?的[，,]?(?:不是|并非)"
    rf"(?P<oldday>{DAY})(?P<oldperiod>{PERIOD})?[。.!！]*$"
)
OLD_FIRST = re.compile(
    rf"^(?:等等|慢着|不对|更正一下|纠正一下)?[，,]?(?:是我|我)?(?:刚才)?(?:{MISTAKE}了)?[，,]?(?:不是|并非)(?P<oldday>{DAY})(?P<oldperiod>{PERIOD})?"
    rf"(?:吃|喝|去|见|做)?的?[，,](?:是|而是)(?P<newday>{DAY})(?P<newperiod>{PERIOD})?"
    r"(?:吃|喝|去|见|做)?的?[。.!！]*$"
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
    clean = text.strip()
    if not clean or "什么" in clean or "哪" in clean:
        return None
    for pattern in (NEW_FIRST, OLD_FIRST):
        found = pattern.fullmatch(clean)
        if found is None:
            continue
        old, new = found["oldday"], found["newday"]
        if DAYS[old] == DAYS[new]:
            return None
        old_period = found.groupdict().get("oldperiod") or ""
        new_period = found.groupdict().get("newperiod") or ""
        return dict(old_day=old, new_day=new, old_ago=DAYS[old], new_ago=DAYS[new],
                    old_period=PERIODS.get(old_period, ""),
                    new_period=PERIODS.get(new_period, ""), text=clean)
    return None


def _cell_period(model, cell):
    try:
        return model.decode(cell)
    except (ValueError, RuntimeError):
        return ""


def apply(model, diary, text, day, turn, variant=0):
    change = parse(text)
    if change is None or diary is None:
        return diary, None
    current = model.advance(diary, day, turn)
    old_ordinal, new_ordinal = day - change["old_ago"], day - change["new_ago"]
    candidates = [row for row in current.rows if row.happened == old_ordinal]
    if not candidates:
        return diary, None
    prior = next((row for row in candidates if row.turn == current.previous), None)
    if prior is None and change["new_period"]:
        matching = [row for row in candidates if (cell := row.get("period")) is not None
                    and _cell_period(model, cell) == change["new_period"]]
        if len(matching) == 1:
            prior = matching[0]
    if prior is None and len(candidates) == 1:
        prior = candidates[0]
    if prior is None:
        prior = max(candidates, key=lambda row: row.turn)

    cells = []
    for cell in prior.cells:
        witness = (*cell.witnesses[-7:], int(turn))
        if cell.field == "day":
            fresh = model.cell("day", str(new_ordinal), int(turn))
            cells.append(replace(fresh, witnesses=witness))
        elif cell.field == "period" and change["new_period"]:
            fresh = model.cell("period", change["new_period"], int(turn))
            cells.append(replace(fresh, old=cell.witnesses, witnesses=witness))
        else:
            cells.append(replace(cell, witnesses=witness))
    if change["new_period"] and not any(cell.field == "period" for cell in cells):
        cells.append(model.cell("period", change["new_period"], int(turn)))
    event = replace(prior, happened=new_ordinal, told=int(day), turn=int(turn), cells=tuple(cells))
    kept = tuple(row for row in current.rows if row is not prior)
    temporary = replace(current, rows=kept, focus=None, previous=0, pending=None, postings=None)
    from . import occasion_habits as consolidation

    habits = consolidation.learn(model, temporary, event)
    state = replace(current, rows=(*kept, event), habits=habits, focus=None, previous=0, pending=None, postings=None)
    old_label, new_label = change["old_day"], change["new_day"]
    period_cell = prior.get("period")
    effective_period = change["new_period"] or (_cell_period(model, period_cell) if period_cell is not None else "")
    options = (
        f"我明白了，{old_label}那次是日期记混。我把同一件经历整体移到{new_label}，旧日期不再保留这条记录。",
        f"这次改的是发生日期，不是食物本身。我已移除{old_label}的旧行，并把来源和内容重写到{new_label}。",
        f"{old_label}那条不是另一件事，而是日期错了。我只保留更正后的{new_label}版本，避免同一经历被算两次。",
        f"我把“{old_label}发生过”撤回，改成“{new_label}发生过”。原轮和更正轮都保留作来源，旧日期不再命中这次经历。",
    )
    details = dict(event="event_time_correction", action="move_occurrence", old_day=old_label, new_day=new_label,
                   old_ordinal=old_ordinal, new_ordinal=new_ordinal, moved_from_turn=prior.turn,
                   new_period=effective_period,
                   old_removed=True, duplicate_added=False, habits_replayed=True,
                   provisional=False, confidence=0.99)
    reading = Reading(options[int(variant) % len(options)], (prior.turn, int(turn)), details, None)
    return state, reading
