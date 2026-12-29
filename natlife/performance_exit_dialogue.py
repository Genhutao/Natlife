"""Split an explicit performance exit from a following ordinary question.

This handles performative voices that do not occupy a persistent role slot, such
as an earlier ``enact_love`` request. The control prefix is consumed before the
semantic readers run, so the remainder cannot inherit the old performance.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Split:
    command: str
    remainder: str


_LEAD = r"(?:好的?|行了?|可以|那(?:就)?|现在|先|请|我们|咱们|你)?"
_COMMAND = (
    r"(?:结束(?:角色)?扮演|停止(?:角色)?(?:扮演|表演)|终止(?:角色)?扮演|退出(?:角色)?扮演|退出角色|"
    r"不演了|不再演了|别演了|不要演了|不用演了|别扮演了|不要扮演了|别再演了|别再扮演了|"
    r"出戏吧?|演完了|就演到这里|恢复(?:原来的)?(?:身份|样子))"
)
_CUT = re.compile(rf"^{_LEAD}[，,]?\s*(?P<command>{_COMMAND})(?P<tail>.*)$", re.IGNORECASE)
_SEP = re.compile(r"^[，,。.!！;；\s]+(?P<rest>.+)$")

EXIT_LINES = (
    "好，已经退出刚才的表演。",
    "刚才那段表演到此结束。",
    "行，回到普通对话。",
    "好，不再演了。",
)


def split(text):
    """Return the explicit exit command and an optional semantic remainder."""
    if not isinstance(text, str):
        return None
    found = _CUT.fullmatch(text.strip())
    if found is None:
        return None
    command, tail = found["command"], found["tail"].strip()
    if not tail or re.fullmatch(r"[，,。.!！;；\s]+", tail):
        return Split(command, "")
    separated = _SEP.fullmatch(tail)
    if separated is None:
        return None
    return Split(command, separated["rest"].strip())


def apply(result, marker, variant=0):
    """Acknowledge the exit without discarding the remainder's semantic result."""
    updated = dict(result)
    prefix = EXIT_LINES[int(variant) % len(EXIT_LINES)]
    body = str(updated.get("text") or "")
    updated["text"] = prefix + body
    updated["performance_exit"] = dict(marker, released=True)
    return updated
