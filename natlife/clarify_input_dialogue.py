"""Clarify isolated single-letter input instead of treating it as thanks."""
from __future__ import annotations

from dataclasses import dataclass
import re

SINGLE_LETTER = re.compile(r"^[A-Za-zＡ-Ｚａ-ｚ][\s\.，,。!！?？~～…]*$")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def propose(text, turn, variant=0):
    if not isinstance(text, str):
        return None
    clean = text.strip()
    if not SINGLE_LETTER.fullmatch(clean):
        return None
    shown = clean[:12]
    letter = next(ch for ch in clean if ch.isalpha())
    options = (
        f"我没从「{shown}」里读出具体意思。你是误按了，还是想用这个字母「{letter}」表达什么？",
        f"「{shown}」看起来只是一个字母。要我把它理解成选项、简称，还是另一种意思？",
        f"我暂时不明白「{shown}」在这里指什么。能补一句完整的话，或告诉我它代表什么吗？",
        f"单看「{shown}」我无法确定你的意思，不会把它当成道谢或新的经历。你想说什么？",
    )
    return Reading(
        options[int(variant) % len(options)], (int(turn),),
        dict(event="clarify_input", action="ask", object=letter,
             answered=False, written=False, confidence=0.92), None,
    )
