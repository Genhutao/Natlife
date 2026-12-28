"""Remove explicit remembered events and matching habits through a verifiable forget operation."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

REMOVE = re.compile(
    r"^(?:请)?(?:你)?把(?P<item>[^，,。；;！？?]{1,18}?)(?:那几次|那几次经历|的经历|这件事|相关记忆)?"
    r"(?:都|全都)?(?:忘掉|忘记|删掉|删除|清除|作废|别再记)[了呀啊呢吧。.!！]*$"
)
RENOUNCE = re.compile(
    r"^(?:我刚才说错了|我说错了|我说反了|更正一下|纠正一下)[，,]?"
    r"我(?:其实)?从来没(?:吃过|喝过|去过|见过|玩过)(?P<item>[^，,。；;！？?]{1,18})[。.!！]*$"
)
VERB = re.compile(r"从来没(?P<verb>吃过|喝过|去过|见过|玩过)")
FIELD_FOR_VERB = {"吃过": "food", "喝过": "food", "去过": "place", "见过": "person", "玩过": "activity"}
QUOTES = "\"“”'‘’ "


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
    found = REMOVE.fullmatch(clean)
    if found is not None:
        item = found["item"].strip(QUOTES)
        if not item or item in ("它", "这个", "那个", "这件事"):
            return None
        verb = VERB.search(clean)
        return dict(item=item, field=FIELD_FOR_VERB.get(verb["verb"]) if verb else None, mode="forget")
    found = RENOUNCE.fullmatch(clean)
    if found is not None:
        item = found["item"].strip(QUOTES)
        if not item:
            return None
        verb = VERB.search(clean)
        return dict(item=item, field=FIELD_FOR_VERB.get(verb["verb"]) if verb else None, mode="renounce")
    return None


def _decoded(model, field, value):
    from .occasion_bank import Cell

    try:
        return model.decode(Cell(field, value, ()))
    except (ValueError, RuntimeError):
        return ""


def apply(model, diary, text, day, turn, variant=0):
    found = parse(text)
    if found is None or diary is None:
        return diary, None
    item, hint = found["item"], found["field"]
    kept_rows, removed_rows, sources = [], 0, []
    for row in diary.rows:
        cells, removed = [], False
        for cell in row.cells:
            match = cell.field not in ("day", "period") and _decoded(model, cell.field, cell.factors) == item
            if hint and cell.field != hint:
                match = False
            if match:
                removed = True
                removed_rows += 1
                sources.extend(cell.witnesses)
            else:
                cells.append(cell)
        if removed and not any(c.field not in ("day", "period") for c in cells):
            continue
        kept_rows.append(replace(row, cells=tuple(cells)) if removed else row)
    kept_habits, removed_habits = [], 0
    for pattern in diary.habits:
        match = _decoded(model, pattern.field, pattern.direction) == item
        if hint and pattern.field != hint:
            match = False
        if match:
            removed_habits += 1
            for witness in pattern.support:
                sources.extend(witness.sources)
        else:
            kept_habits.append(pattern)
    sources = tuple(sorted(set(sources)))
    if not removed_rows and not removed_habits:
        options = (
            f"我没有找到与「{item}」对应的已记经历或习惯，所以没有可清除的内容。",
            f"这次记录里没有关于「{item}」的可撤回记忆。",
            f"我检查了情节记录和习惯模式，没有找到「{item}」。",
        )
        return diary, Reading(
            options[int(variant) % len(options)], (), dict(event="forget", action="none",
                object=item, field=hint or "unknown", removed_rows=0, removed_habits=0,
                verified=True, confidence=0.98), None
        )
    cleared = replace(
        diary, rows=tuple(kept_rows), habits=tuple(kept_habits),
        focus=None, previous=0, pending=None, postings=None,
    )
    cleared = model.advance(cleared, day, turn)
    options = (
        f"我已清除与「{item}」有关的 {removed_rows} 条情节和 {removed_habits} 个习惯模式，不能再把它当作长期事实。",
        f"「{item}」对应的记忆已移除：情节 {removed_rows} 条，习惯 {removed_habits} 个。",
        f"已按你的撤回清除「{item}」的记录，后续不会再从剩余支持里恢复。",
    )
    return cleared, Reading(
        options[int(variant) % len(options)], sources, dict(event="forget", action="remove",
            object=item, field=hint or "inferred", removed_rows=removed_rows,
            removed_habits=removed_habits, verified=True, confidence=0.99), None
    )
