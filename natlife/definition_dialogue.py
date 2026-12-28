"""Recognize definition questions before a conversational-topic head can misroute them."""
from __future__ import annotations

from dataclasses import dataclass
import re

LEADING = re.compile(
    r"^(?:请问|你知道|你明白|你觉得)?(?:什么是|什么叫|何为)(?P<topic>[^，。！？?!]{1,20}?)[吗呢呀？?。]*$"
)
TRAILING = re.compile(
    r"^(?:请问|你知道|你明白|你觉得|请解释一下|解释一下|说说)?"
    r"(?P<topic>[^，。！？?!]{1,20}?)(?:到底是什么|是什么意思|是什么东西|的含义是什么|怎么解释|是什么|是啥)"
    r"[吗呢呀？?。]*$"
)
BANNED = re.compile(r"我|你|他|她|喜欢|爱|讨厌|记得|说了|想|如果|假如|据说|听说|转述|翻译|举例|这句话|\?")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def target(text):
    if not isinstance(text, str):
        return None
    clean = text.strip()
    for pattern in (LEADING, TRAILING):
        found = pattern.fullmatch(clean)
        if found and not BANNED.search(found["topic"]):
            return found["topic"]
    return None


def propose(text, variant=0):
    topic = target(text)
    if topic is None:
        return None
    options = (
        f"你是在问「{topic}」这个概念是什么。我暂时没有学到它可靠的定义，不会把这个问题误当成你的爱好。",
        f"我明白你想知道「{topic}」是什么，但我目前没有足够可靠的定义，先不乱猜。",
        f"关于「{topic}」是什么，我还缺可靠知识。你问的是概念本身，不是你或我的喜好。",
        f"我知道你在问「{topic}」的含义；这个概念的定义我现在还没有把握，不能装作知道。",
    )
    return Reading(
        options[variant % len(options)],
        (),
        dict(event="definition", action="unknown", object=topic, confidence=0.98, answered=False),
    )
